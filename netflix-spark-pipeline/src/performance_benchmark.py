"""
Performance Benchmarking Module: Spark vs Pandas Comparison.

Provides comprehensive benchmarking tools to compare execution times
between Apache Spark and Pandas for various data operations.
"""

import logging
import time
from typing import Dict, List, Callable, Any, Optional
from dataclasses import dataclass, asdict
import json

import pandas as pd
import numpy as np
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, count, avg, sum as spark_sum


@dataclass
class BenchmarkResult:
    """Result of a single benchmark operation."""
    operation: str
    dataset_size: int
    spark_time: float
    pandas_time: float
    speedup: float
    spark_memory_mb: Optional[float] = None
    pandas_memory_mb: Optional[float] = None


class PerformanceBenchmark:
    """
    Benchmarking framework for comparing Spark vs Pandas performance.
    
    This class provides standardized methods to measure and compare
    execution times for common data operations.
    """
    
    def __init__(
        self,
        spark: SparkSession,
        logger: Optional[logging.Logger] = None,
        warmup_iterations: int = 1
    ):
        """
        Initialize the Performance Benchmark.
        
        Args:
            spark: Active SparkSession
            logger: Optional logger instance
            warmup_iterations: Number of warmup runs before timing
        """
        self.spark = spark
        self.logger = logger or logging.getLogger(__name__)
        self.warmup_iterations = warmup_iterations
        self.results: List[BenchmarkResult] = []
    
    def _time_execution(self, func: Callable, *args, **kwargs) -> tuple[Any, float]:
        """
        Time the execution of a function.
        
        Args:
            func: Function to time
            *args: Positional arguments
            **kwargs: Keyword arguments
            
        Returns:
            Tuple of (result, execution_time_seconds)
        """
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        execution_time = end_time - start_time
        
        return result, execution_time
    
    def benchmark_csv_loading(
        self,
        file_path: str,
        pandas_read_func: Optional[Callable] = None
    ) -> BenchmarkResult:
        """
        Benchmark CSV loading performance.
        
        Args:
            file_path: Path to CSV file
            pandas_read_func: Optional custom pandas read function
            
        Returns:
            BenchmarkResult with timing information
        """
        self.logger.info(f"Benchmarking CSV loading: {file_path}")
        
        # Warmup runs
        for _ in range(self.warmup_iterations):
            _ = self.spark.read.csv(file_path, header=True, inferSchema=True)
            _.unpersist()
        
        # Spark timing
        spark_df, spark_time = self._time_execution(
            self.spark.read.csv, file_path, header=True, inferSchema=True
        )
        dataset_size = spark_df.count()
        spark_df.unpersist()
        
        # Pandas timing
        if pandas_read_func:
            pandas_df, pandas_time = self._time_execution(pandas_read_func, file_path)
        else:
            pandas_df, pandas_time = self._time_execution(pd.read_csv, file_path)
        
        del pandas_df
        
        speedup = pandas_time / spark_time if spark_time > 0 else float('inf')
        
        result = BenchmarkResult(
            operation="CSV Loading",
            dataset_size=dataset_size,
            spark_time=spark_time,
            pandas_time=pandas_time,
            speedup=speedup
        )
        
        self.results.append(result)
        self.logger.info(f"CSV Loading: Spark={spark_time:.3f}s, Pandas={pandas_time:.3f}s, Speedup={speedup:.2f}x")
        
        return result
    
    def benchmark_groupby_aggregation(
        self,
        spark_df: DataFrame,
        pandas_df: pd.DataFrame,
        group_col: str,
        agg_col: str,
        agg_func: str = "mean"
    ) -> BenchmarkResult:
        """
        Benchmark groupby aggregation performance.
        
        Args:
            spark_df: Spark DataFrame
            pandas_df: Pandas DataFrame
            group_col: Column to group by
            agg_col: Column to aggregate
            agg_func: Aggregation function (mean, sum, count)
            
        Returns:
            BenchmarkResult with timing information
        """
        self.logger.info(f"Benchmarking GroupBy aggregation: {group_col} -> {agg_func}({agg_col})")
        
        dataset_size = spark_df.count()
        
        # Spark timing
        def spark_groupby():
            if agg_func == "mean":
                return spark_df.groupBy(group_col).agg(avg(agg_col).alias(f"{agg_func}_{agg_col}")).collect()
            elif agg_func == "sum":
                return spark_df.groupBy(group_col).agg(spark_sum(agg_col).alias(f"{agg_func}_{agg_col}")).collect()
            else:  # count
                return spark_df.groupBy(group_col).count().collect()
        
        # Warmup
        for _ in range(self.warmup_iterations):
            _ = spark_groupby()
        
        _, spark_time = self._time_execution(spark_groupby)
        
        # Pandas timing
        def pandas_groupby():
            if agg_func == "mean":
                return pandas_df.groupby(group_col)[agg_col].mean()
            elif agg_func == "sum":
                return pandas_df.groupby(group_col)[agg_col].sum()
            else:  # count
                return pandas_df.groupby(group_col).size()
        
        _, pandas_time = self._time_execution(pandas_groupby)
        
        speedup = pandas_time / spark_time if spark_time > 0 else float('inf')
        
        result = BenchmarkResult(
            operation=f"GroupBy {agg_func.upper()}",
            dataset_size=dataset_size,
            spark_time=spark_time,
            pandas_time=pandas_time,
            speedup=speedup
        )
        
        self.results.append(result)
        self.logger.info(f"GroupBy {agg_func.upper()}: Spark={spark_time:.3f}s, Pandas={pandas_time:.3f}s, Speedup={speedup:.2f}x")
        
        return result
    
    def benchmark_complex_filter(
        self,
        spark_df: DataFrame,
        pandas_df: pd.DataFrame,
        conditions: Dict[str, Any]
    ) -> BenchmarkResult:
        """
        Benchmark complex filtering with multiple conditions.
        
        Args:
            spark_df: Spark DataFrame
            pandas_df: Pandas DataFrame
            conditions: Dictionary of column->value conditions
            
        Returns:
            BenchmarkResult with timing information
        """
        self.logger.info(f"Benchmarking complex filter with {len(conditions)} conditions")
        
        dataset_size = spark_df.count()
        
        # Spark timing
        def spark_filter():
            result = spark_df
            for col_name, value in conditions.items():
                result = result.filter(col(col_name) == value)
            return result.count()
        
        # Warmup
        for _ in range(self.warmup_iterations):
            _ = spark_filter()
        
        _, spark_time = self._time_execution(spark_filter)
        
        # Pandas timing
        def pandas_filter():
            result = pandas_df
            for col_name, value in conditions.items():
                result = result[result[col_name] == value]
            return len(result)
        
        _, pandas_time = self._time_execution(pandas_filter)
        
        speedup = pandas_time / spark_time if spark_time > 0 else float('inf')
        
        result = BenchmarkResult(
            operation="Complex Filter",
            dataset_size=dataset_size,
            spark_time=spark_time,
            pandas_time=pandas_time,
            speedup=speedup
        )
        
        self.results.append(result)
        self.logger.info(f"Complex Filter: Spark={spark_time:.3f}s, Pandas={pandas_time:.3f}s, Speedup={speedup:.2f}x")
        
        return result
    
    def benchmark_string_operations(
        self,
        spark_df: DataFrame,
        pandas_df: pd.DataFrame,
        text_col: str
    ) -> BenchmarkResult:
        """
        Benchmark string transformation operations.
        
        Args:
            spark_df: Spark DataFrame
            pandas_df: Pandas DataFrame
            text_col: Text column to process
            
        Returns:
            BenchmarkResult with timing information
        """
        from pyspark.sql.functions import lower as spark_lower, length, regexp_replace
        
        self.logger.info(f"Benchmarking string operations on column: {text_col}")
        
        dataset_size = spark_df.count()
        
        # Spark timing
        def spark_string_ops():
            return spark_df.select(
                spark_lower(col(text_col)).alias(f"{text_col}_lower"),
                length(col(text_col)).alias(f"{text_col}_length"),
                regexp_replace(col(text_col), "[^a-zA-Z0-9\\s]", "").alias(f"{text_col}_clean")
            ).collect()
        
        # Warmup
        for _ in range(self.warmup_iterations):
            _ = spark_string_ops()
        
        _, spark_time = self._time_execution(spark_string_ops)
        
        # Pandas timing
        def pandas_string_ops():
            return pd.DataFrame({
                f"{text_col}_lower": pandas_df[text_col].str.lower(),
                f"{text_col}_length": pandas_df[text_col].str.len(),
                f"{text_col}_clean": pandas_df[text_col].str.replace(r"[^a-zA-Z0-9\\s]", "", regex=True)
            })
        
        _, pandas_time = self._time_execution(pandas_string_ops)
        
        speedup = pandas_time / spark_time if spark_time > 0 else float('inf')
        
        result = BenchmarkResult(
            operation="String Operations",
            dataset_size=dataset_size,
            spark_time=spark_time,
            pandas_time=pandas_time,
            speedup=speedup
        )
        
        self.results.append(result)
        self.logger.info(f"String Ops: Spark={spark_time:.3f}s, Pandas={pandas_time:.3f}s, Speedup={speedup:.2f}x")
        
        return result
    
    def get_summary_report(self) -> Dict[str, Any]:
        """
        Generate a summary report of all benchmark results.
        
        Returns:
            Dictionary with benchmark statistics
        """
        if not self.results:
            return {"message": "No benchmarks have been run yet"}
        
        total_tests = len(self.results)
        spark_wins = sum(1 for r in self.results if r.speedup > 1.0)
        pandas_wins = sum(1 for r in self.results if r.speedup <= 1.0)
        avg_speedup = np.mean([r.speedup for r in self.results])
        max_speedup = max([r.speedup for r in self.results])
        
        return {
            "total_benchmarks": total_tests,
            "spark_wins": spark_wins,
            "pandas_wins": pandas_wins,
            "average_speedup": round(avg_speedup, 2),
            "max_speedup": round(max_speedup, 2),
            "details": [asdict(r) for r in self.results]
        }
    
    def save_results(self, filepath: str) -> None:
        """
        Save benchmark results to JSON file.
        
        Args:
            filepath: Path to save JSON results
        """
        report = self.get_summary_report()
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        self.logger.info(f"Benchmark results saved to {filepath}")
    
    def print_summary_table(self) -> None:
        """Print a formatted summary table of results."""
        if not self.results:
            print("No benchmark results available.")
            return
        
        print("\n" + "=" * 80)
        print("PERFORMANCE BENCHMARK SUMMARY: Spark vs Pandas")
        print("=" * 80)
        print(f"{'Operation':<25} {'Rows':<10} {'Spark (s)':<12} {'Pandas (s)':<12} {'Speedup':<10}")
        print("-" * 80)
        
        for result in self.results:
            print(f"{result.operation:<25} {result.dataset_size:<10,} "
                  f"{result.spark_time:<12.3f} {result.pandas_time:<12.3f} "
                  f"{result.speedup:<10.2f}x")
        
        print("-" * 80)
        summary = self.get_summary_report()
        print(f"Summary: Spark wins {summary['spark_wins']}/{summary['total_benchmarks']} tests")
        print(f"Average Speedup: {summary['average_speedup']:.2f}x")
        print(f"Max Speedup: {summary['max_speedup']:.2f}x")
        print("=" * 80 + "\n")
