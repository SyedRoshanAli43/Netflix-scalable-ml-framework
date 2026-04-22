"""
Netflix EDA Spark Project - Source Package

This package contains modules for large-scale distributed data processing
using Apache Spark for Netflix content analysis.
"""

__version__ = "1.0.0"
__author__ = "Data Science Research Portfolio"

from .utils import setup_logging, create_spark_session
from .data_quality import DataQualityReport
from .ml_recommender import ContentRecommender
from .performance_benchmark import PerformanceBenchmark
from .postgres_export import PostgresExporter

__all__ = [
    "setup_logging",
    "create_spark_session", 
    "DataQualityReport",
    "ContentRecommender",
    "PerformanceBenchmark",
    "PostgresExporter"
]
