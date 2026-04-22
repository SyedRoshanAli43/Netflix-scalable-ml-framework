"""
Utility functions for Netflix EDA Spark Project.

Contains logging setup, Spark session creation, and helper functions.
"""

import logging
import sys
from typing import Optional
from datetime import datetime
from pyspark.sql import SparkSession


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    log_format: Optional[str] = None
) -> logging.Logger:
    """
    Configure logging for the application.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional file path for log output
        log_format: Optional custom log format string
        
    Returns:
        Configured logger instance
    """
    if log_format is None:
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Create logger
    logger = logging.getLogger('netflix_eda')
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_formatter = logging.Formatter(log_format)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_formatter = logging.Formatter(log_format)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    return logger


def create_spark_session(
    app_name: str = "Netflix EDA",
    master: str = "local[*]",
    memory: str = "2g",
    log_level: str = "WARN"
) -> SparkSession:
    """
    Create and configure a Spark session.
    
    Args:
        app_name: Application name for Spark UI
        master: Spark master URL (default: local with all cores)
        memory: Driver memory allocation
        log_level: Spark logging level
        
    Returns:
        Configured SparkSession
    """
    spark = SparkSession.builder \
        .appName(app_name) \
        .master(master) \
        .config("spark.driver.memory", memory) \
        .config("spark.executor.memory", memory) \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
        .config("spark.sql.shuffle.partitions", "200") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel(log_level)
    
    return spark


def log_execution_time(logger: logging.Logger):
    """
    Decorator to log function execution time.
    
    Args:
        logger: Logger instance to use
        
    Returns:
        Decorator function
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            start_time = datetime.now()
            logger.info(f"Starting {func.__name__}...")
            
            try:
                result = func(*args, **kwargs)
                end_time = datetime.now()
                duration = (end_time - start_time).total_seconds()
                logger.info(f"Completed {func.__name__} in {duration:.2f} seconds")
                return result
            except Exception as e:
                end_time = datetime.now()
                duration = (end_time - start_time).total_seconds()
                logger.error(f"Failed {func.__name__} after {duration:.2f} seconds: {str(e)}")
                raise
        
        return wrapper
    return decorator


def format_number(num: float, precision: int = 2) -> str:
    """Format numbers for display with specified precision."""
    return f"{num:,.{precision}f}"


def save_text_report(content: str, filepath: str) -> None:
    """Save text content to a file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)


def ensure_directory(directory: str) -> str:
    """Ensure directory exists, create if not."""
    import os
    os.makedirs(directory, exist_ok=True)
    return directory
