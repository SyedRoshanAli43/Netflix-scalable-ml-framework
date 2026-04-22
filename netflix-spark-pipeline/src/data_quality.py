"""
Data Quality Report Generator Module.

Provides comprehensive data quality analysis including missing values,
duplicates, outliers, and statistical summaries.
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import json

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    col, count, when, isnan, mean, stddev, min, max,
    countDistinct, approx_count_distinct, trim, lower
)
from pyspark.sql.types import NumericType, StringType


@dataclass
class ColumnQualityMetrics:
    """Data quality metrics for a single column."""
    column_name: str
    data_type: str
    total_count: int
    null_count: int
    null_percentage: float
    distinct_count: int
    distinct_percentage: float
    empty_string_count: Optional[int] = None
    whitespace_only_count: Optional[int] = None


@dataclass
class DataQualityReport:
    """Complete data quality report."""
    dataset_name: str
    total_rows: int
    total_columns: int
    duplicate_rows: int
    duplicate_percentage: float
    column_metrics: List[ColumnQualityMetrics]
    timestamp: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert report to dictionary."""
        return asdict(self)
    
    def to_json(self, filepath: Optional[str] = None) -> str:
        """Convert report to JSON string and optionally save."""
        json_str = json.dumps(self.to_dict(), indent=2, default=str)
        if filepath:
            with open(filepath, 'w') as f:
                f.write(json_str)
        return json_str


class DataQualityAnalyzer:
    """
    Analyzer for generating comprehensive data quality reports.
    
    This class provides methods to analyze DataFrames and generate
    detailed quality reports including missing values, duplicates,
    and statistical summaries.
    """
    
    def __init__(self, spark: SparkSession, logger: Optional[logging.Logger] = None):
        """
        Initialize the Data Quality Analyzer.
        
        Args:
            spark: Active SparkSession
            logger: Optional logger instance
        """
        self.spark = spark
        self.logger = logger or logging.getLogger(__name__)
    
    def analyze_missing_values(self, df: DataFrame) -> DataFrame:
        """
        Calculate missing value counts and percentages for each column.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with missing value statistics
        """
        self.logger.info("Analyzing missing values...")
        
        total_count = df.count()
        
        # Calculate null counts for each column
        null_counts = df.select([
            count(when(col(c).isNull() | isnan(c), c)).alias(c)
            for c in df.columns
        ])
        
        # Calculate percentages
        null_percentages = df.select([
            ((count(when(col(c).isNull() | isnan(c), c)) / total_count) * 100).alias(f"{c}_pct")
            for c in df.columns
        ])
        
        self.logger.info(f"Missing value analysis completed for {len(df.columns)} columns")
        
        return null_counts, null_percentages
    
    def detect_duplicates(self, df: DataFrame, subset: Optional[List[str]] = None) -> int:
        """
        Detect and count duplicate rows.
        
        Args:
            df: Input DataFrame
            subset: Optional list of columns to check for duplicates
            
        Returns:
            Number of duplicate rows
        """
        self.logger.info("Detecting duplicate rows...")
        
        if subset:
            duplicates = df.groupBy(*subset).count().filter(col("count") > 1)
        else:
            duplicates = df.groupBy(df.columns).count().filter(col("count") > 1)
        
        duplicate_count = duplicates.count()
        self.logger.info(f"Found {duplicate_count} duplicate rows")
        
        return duplicate_count
    
    def analyze_column_quality(self, df: DataFrame, column: str) -> ColumnQualityMetrics:
        """
        Analyze quality metrics for a single column.
        
        Args:
            df: Input DataFrame
            column: Column name to analyze
            
        Returns:
            ColumnQualityMetrics with detailed statistics
        """
        total_count = df.count()
        
        # Get data type
        data_type = str(df.schema[column].dataType)
        
        # Null count and percentage
        null_count = df.filter(col(column).isNull() | isnan(col(column))).count()
        null_percentage = (null_count / total_count) * 100 if total_count > 0 else 0
        
        # Distinct count
        distinct_count = df.select(column).distinct().count()
        distinct_percentage = (distinct_count / total_count) * 100 if total_count > 0 else 0
        
        # String-specific checks
        empty_count = None
        whitespace_count = None
        
        if isinstance(df.schema[column].dataType, StringType):
            empty_count = df.filter(col(column) == "").count()
            whitespace_count = df.filter(trim(col(column)) == "").filter(col(column) != "").count()
        
        return ColumnQualityMetrics(
            column_name=column,
            data_type=data_type,
            total_count=total_count,
            null_count=null_count,
            null_percentage=null_percentage,
            distinct_count=distinct_count,
            distinct_percentage=distinct_percentage,
            empty_string_count=empty_count,
            whitespace_only_count=whitespace_count
        )
    
    def generate_full_report(
        self,
        df: DataFrame,
        dataset_name: str = "dataset"
    ) -> DataQualityReport:
        """
        Generate a comprehensive data quality report.
        
        Args:
            df: Input DataFrame
            dataset_name: Name identifier for the dataset
            
        Returns:
            Complete DataQualityReport
        """
        from datetime import datetime
        
        self.logger.info(f"Generating full data quality report for {dataset_name}...")
        
        # Basic statistics
        total_rows = df.count()
        total_columns = len(df.columns)
        
        # Duplicate analysis
        duplicate_rows = self.detect_duplicates(df)
        duplicate_percentage = (duplicate_rows / total_rows) * 100 if total_rows > 0 else 0
        
        # Column-level analysis
        column_metrics = []
        for column in df.columns:
            metrics = self.analyze_column_quality(df, column)
            column_metrics.append(metrics)
        
        report = DataQualityReport(
            dataset_name=dataset_name,
            total_rows=total_rows,
            total_columns=total_columns,
            duplicate_rows=duplicate_rows,
            duplicate_percentage=duplicate_percentage,
            column_metrics=column_metrics,
            timestamp=datetime.now().isoformat()
        )
        
        self.logger.info(f"Data quality report generated: {total_rows} rows, {total_columns} columns")
        
        return report
    
    def generate_summary_text(self, report: DataQualityReport) -> str:
        """
        Generate a human-readable text summary of the quality report.
        
        Args:
            report: DataQualityReport to summarize
            
        Returns:
            Formatted text summary
        """
        lines = [
            "=" * 80,
            f"DATA QUALITY REPORT: {report.dataset_name}",
            "=" * 80,
            f"Generated: {report.timestamp}",
            "",
            "OVERVIEW",
            "-" * 40,
            f"Total Rows:          {report.total_rows:,}",
            f"Total Columns:       {report.total_columns}",
            f"Duplicate Rows:      {report.duplicate_rows:,} ({report.duplicate_percentage:.2f}%)",
            "",
            "COLUMN QUALITY METRICS",
            "-" * 40,
        ]
        
        for metric in report.column_metrics:
            lines.extend([
                f"\n{metric.column_name} ({metric.data_type})",
                f"  Null Values:       {metric.null_count:,} ({metric.null_percentage:.2f}%)",
                f"  Distinct Values:   {metric.distinct_count:,} ({metric.distinct_percentage:.2f}%)",
            ])
            if metric.empty_string_count is not None:
                lines.append(f"  Empty Strings:     {metric.empty_string_count:,}")
            if metric.whitespace_only_count is not None:
                lines.append(f"  Whitespace Only:   {metric.whitespace_only_count:,}")
        
        lines.extend([
            "",
            "=" * 80,
        ])
        
        return "\n".join(lines)
