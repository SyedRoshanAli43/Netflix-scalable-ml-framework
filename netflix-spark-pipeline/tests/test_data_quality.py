"""
Unit tests for Data Quality module.

Tests the DataQualityAnalyzer class and related functionality.
"""

import pytest
import sys
import os
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType

from data_quality import DataQualityAnalyzer, ColumnQualityMetrics, DataQualityReport


@pytest.fixture(scope="session")
def spark():
    """Create a Spark session for testing."""
    spark = SparkSession.builder \
        .appName("Test Data Quality") \
        .master("local[2]") \
        .config("spark.sql.shuffle.partitions", "2") \
        .getOrCreate()
    
    yield spark
    
    spark.stop()


@pytest.fixture
def sample_df(spark):
    """Create a sample DataFrame for testing."""
    data = [
        ("1", "Movie", "Title A", "Director A", "US", 2020),
        ("2", "TV Show", "Title B", None, "UK", 2021),
        ("3", "Movie", "Title C", "Director C", None, None),
        ("4", "Movie", "Title D", "Director D", "US", 2019),
        ("5", "TV Show", "Title E", "Director E", "CA", 2020),
    ]
    
    schema = StructType([
        StructField("id", StringType(), True),
        StructField("type", StringType(), True),
        StructField("title", StringType(), True),
        StructField("director", StringType(), True),
        StructField("country", StringType(), True),
        StructField("year", IntegerType(), True),
    ])
    
    return spark.createDataFrame(data, schema)


@pytest.fixture
def analyzer(spark):
    """Create a DataQualityAnalyzer instance."""
    return DataQualityAnalyzer(spark)


class TestColumnQualityMetrics:
    """Tests for ColumnQualityMetrics dataclass."""
    
    def test_column_quality_metrics_creation(self):
        """Test creating ColumnQualityMetrics instance."""
        metrics = ColumnQualityMetrics(
            column_name="test_col",
            data_type="StringType",
            total_count=100,
            null_count=10,
            null_percentage=10.0,
            distinct_count=50,
            distinct_percentage=50.0
        )
        
        assert metrics.column_name == "test_col"
        assert metrics.null_count == 10
        assert metrics.null_percentage == 10.0


class TestDataQualityAnalyzer:
    """Tests for DataQualityAnalyzer class."""
    
    def test_analyze_missing_values(self, analyzer, sample_df):
        """Test missing value analysis."""
        null_counts, null_percentages = analyzer.analyze_missing_values(sample_df)
        
        # Check that results are DataFrames
        assert null_counts is not None
        assert null_percentages is not None
        
        # Check null count values
        null_data = null_counts.collect()[0].asDict()
        assert null_data['director'] == 1  # One null director
        assert null_data['country'] == 1   # One null country
        assert null_data['year'] == 1     # One null year
    
    def test_detect_duplicates_no_duplicates(self, analyzer, sample_df):
        """Test duplicate detection with no duplicates."""
        duplicates = analyzer.detect_duplicates(sample_df)
        assert duplicates == 0
    
    def test_detect_duplicates_with_duplicates(self, analyzer, spark):
        """Test duplicate detection with duplicates."""
        data = [
            ("1", "Movie", "Title A"),
            ("1", "Movie", "Title A"),  # Duplicate
            ("2", "TV Show", "Title B"),
        ]
        
        schema = StructType([
            StructField("id", StringType(), True),
            StructField("type", StringType(), True),
            StructField("title", StringType(), True),
        ])
        
        df_with_dups = spark.createDataFrame(data, schema)
        duplicates = analyzer.detect_duplicates(df_with_dups)
        assert duplicates == 1
    
    def test_analyze_column_quality(self, analyzer, sample_df):
        """Test single column quality analysis."""
        metrics = analyzer.analyze_column_quality(sample_df, "director")
        
        assert metrics.column_name == "director"
        assert metrics.total_count == 5
        assert metrics.null_count == 1
        assert metrics.null_percentage == 20.0
        assert metrics.distinct_count == 4
    
    def test_analyze_column_quality_numeric(self, analyzer, sample_df):
        """Test column quality analysis for numeric column."""
        metrics = analyzer.analyze_column_quality(sample_df, "year")
        
        assert metrics.column_name == "year"
        assert metrics.data_type == "IntegerType"
        assert metrics.null_count == 1
    
    def test_generate_full_report(self, analyzer, sample_df):
        """Test generating complete data quality report."""
        report = analyzer.generate_full_report(sample_df, "test_dataset")
        
        assert report.dataset_name == "test_dataset"
        assert report.total_rows == 5
        assert report.total_columns == 6
        assert len(report.column_metrics) == 6
        assert report.timestamp is not None
    
    def test_report_to_dict(self, analyzer, sample_df):
        """Test converting report to dictionary."""
        report = analyzer.generate_full_report(sample_df, "test_dataset")
        report_dict = report.to_dict()
        
        assert report_dict['dataset_name'] == "test_dataset"
        assert report_dict['total_rows'] == 5
        assert 'column_metrics' in report_dict
    
    def test_generate_summary_text(self, analyzer, sample_df):
        """Test generating human-readable summary."""
        report = analyzer.generate_full_report(sample_df, "test_dataset")
        summary = analyzer.generate_summary_text(report)
        
        assert "DATA QUALITY REPORT" in summary
        assert "test_dataset" in summary
        assert "Total Rows" in summary
        assert "director" in summary


class TestDataQualityIntegration:
    """Integration tests for data quality workflow."""
    
    def test_complete_workflow(self, spark, tmp_path):
        """Test complete data quality analysis workflow."""
        # Create test data
        data = [
            ("1", "Movie", "Title A", "Director A"),
            ("2", "TV Show", None, "Director B"),  # Missing title
            ("3", "Movie", "Title C", None),       # Missing director
        ]
        
        schema = StructType([
            StructField("id", StringType(), True),
            StructField("type", StringType(), True),
            StructField("title", StringType(), True),
            StructField("director", StringType(), True),
        ])
        
        df = spark.createDataFrame(data, schema)
        analyzer = DataQualityAnalyzer(spark)
        
        # Generate report
        report = analyzer.generate_full_report(df, "integration_test")
        
        # Verify results
        assert report.total_rows == 3
        assert report.total_columns == 4
        
        # Find title column metrics
        title_metrics = next(m for m in report.column_metrics if m.column_name == "title")
        assert title_metrics.null_count == 1
        
        # Save to JSON
        json_file = tmp_path / "quality_report.json"
        report.to_json(str(json_file))
        assert json_file.exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
