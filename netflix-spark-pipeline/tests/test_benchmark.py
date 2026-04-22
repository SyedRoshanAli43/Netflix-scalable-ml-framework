"""
Unit tests for Performance Benchmark module.

Tests the PerformanceBenchmark class and timing functions.
"""

import pytest
import sys
import os
import time

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
import pandas as pd

from performance_benchmark import PerformanceBenchmark, BenchmarkResult


@pytest.fixture(scope="session")
def spark():
    """Create a Spark session for testing."""
    spark = SparkSession.builder \
        .appName("Test Benchmark") \
        .master("local[2]") \
        .config("spark.sql.shuffle.partitions", "2") \
        .getOrCreate()
    
    yield spark
    
    spark.stop()


@pytest.fixture
def sample_data(spark):
    """Create sample data for testing."""
    data = [
        ("A", 1, 100),
        ("A", 2, 200),
        ("B", 1, 150),
        ("B", 2, 250),
        ("C", 1, 120),
    ]
    
    schema = StructType([
        StructField("category", StringType(), True),
        StructField("subcategory", IntegerType(), True),
        StructField("value", IntegerType(), True),
    ])
    
    spark_df = spark.createDataFrame(data, schema)
    pandas_df = spark_df.toPandas()
    
    return spark_df, pandas_df


@pytest.fixture
def benchmark(spark):
    """Create a PerformanceBenchmark instance."""
    return PerformanceBenchmark(spark, warmup_iterations=0)


class TestBenchmarkResult:
    """Tests for BenchmarkResult dataclass."""
    
    def test_benchmark_result_creation(self):
        """Test creating BenchmarkResult instance."""
        result = BenchmarkResult(
            operation="Test Op",
            dataset_size=1000,
            spark_time=0.5,
            pandas_time=1.0,
            speedup=2.0
        )
        
        assert result.operation == "Test Op"
        assert result.dataset_size == 1000
        assert result.spark_time == 0.5
        assert result.pandas_time == 1.0
        assert result.speedup == 2.0


class TestPerformanceBenchmark:
    """Tests for PerformanceBenchmark class."""
    
    def test_time_execution(self, benchmark):
        """Test the timing function."""
        def sample_func(x):
            time.sleep(0.01)
            return x * 2
        
        result, exec_time = benchmark._time_execution(sample_func, 5)
        
        assert result == 10
        assert exec_time >= 0.01
        assert isinstance(exec_time, float)
    
    def test_benchmark_groupby_aggregation(self, benchmark, sample_data):
        """Test GroupBy aggregation benchmark."""
        spark_df, pandas_df = sample_data
        
        result = benchmark.benchmark_groupby_aggregation(
            spark_df, pandas_df, "category", "value", "mean"
        )
        
        assert result.operation == "GroupBy MEAN"
        assert result.dataset_size == 5
        assert result.spark_time > 0
        assert result.pandas_time > 0
        assert result.speedup > 0
    
    def test_benchmark_complex_filter(self, benchmark, sample_data):
        """Test complex filter benchmark."""
        spark_df, pandas_df = sample_data
        conditions = {"category": "A", "subcategory": 1}
        
        result = benchmark.benchmark_complex_filter(spark_df, pandas_df, conditions)
        
        assert result.operation == "Complex Filter"
        assert result.dataset_size == 5
        assert result.spark_time > 0
        assert result.pandas_time > 0
    
    def test_get_summary_report(self, benchmark, sample_data):
        """Test summary report generation."""
        spark_df, pandas_df = sample_data
        
        # Run a benchmark
        benchmark.benchmark_groupby_aggregation(
            spark_df, pandas_df, "category", "value", "count"
        )
        
        summary = benchmark.get_summary_report()
        
        assert summary["total_benchmarks"] == 1
        assert "spark_wins" in summary
        assert "pandas_wins" in summary
        assert "average_speedup" in summary
        assert "details" in summary
    
    def test_get_summary_report_empty(self, benchmark):
        """Test summary report when no benchmarks run."""
        summary = benchmark.get_summary_report()
        
        assert "message" in summary
        assert summary["message"] == "No benchmarks have been run yet"
    
    def test_save_results(self, benchmark, sample_data, tmp_path):
        """Test saving benchmark results to file."""
        spark_df, pandas_df = sample_data
        
        # Run a benchmark
        benchmark.benchmark_groupby_aggregation(
            spark_df, pandas_df, "category", "value", "mean"
        )
        
        results_file = tmp_path / "benchmark_results.json"
        benchmark.save_results(str(results_file))
        
        assert results_file.exists()
        
        # Verify file content
        import json
        with open(results_file, 'r') as f:
            data = json.load(f)
        
        assert data["total_benchmarks"] == 1


class TestPerformanceBenchmarkIntegration:
    """Integration tests for the full benchmarking workflow."""
    
    def test_multiple_benchmarks(self, spark, tmp_path):
        """Test running multiple benchmarks and generating summary."""
        # Create test data
        data = [(f"cat{i % 3}", i, i * 10) for i in range(100)]
        
        schema = StructType([
            StructField("category", StringType(), True),
            StructField("id", IntegerType(), True),
            StructField("value", IntegerType(), True),
        ])
        
        spark_df = spark.createDataFrame(data, schema)
        pandas_df = pd.DataFrame(data, columns=["category", "id", "value"])
        
        benchmark = PerformanceBenchmark(spark, warmup_iterations=0)
        
        # Run multiple benchmarks
        benchmark.benchmark_groupby_aggregation(
            spark_df, pandas_df, "category", "value", "mean"
        )
        benchmark.benchmark_complex_filter(
            spark_df, pandas_df, {"category": "cat0"}
        )
        
        # Generate summary
        summary = benchmark.get_summary_report()
        assert summary["total_benchmarks"] == 2
        
        # Save and verify
        results_file = tmp_path / "full_benchmark.json"
        benchmark.save_results(str(results_file))
        assert results_file.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
