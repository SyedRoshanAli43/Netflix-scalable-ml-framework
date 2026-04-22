"""
Netflix EDA Main Analysis Pipeline.

Complete end-to-end data analysis pipeline including:
- Data loading and validation
- Exploratory Data Analysis
- Data quality reporting
- Machine Learning recommendations
- Performance benchmarking
- PostgreSQL export
"""

import os
import sys
import logging
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, count, when, isnan, avg, sum as spark_sum,
    year, month, to_date, regexp_replace, trim
)
from pyspark.sql.types import IntegerType

from src.utils import setup_logging, create_spark_session, ensure_directory, log_execution_time
from src.data_quality import DataQualityAnalyzer
from src.ml_recommender import ContentRecommender
from src.performance_benchmark import PerformanceBenchmark
from src.postgres_export import PostgresExporter


def load_data(spark: SparkSession, data_path: str, logger: logging.Logger):
    """Load Netflix dataset from CSV."""
    logger.info(f"Loading data from: {data_path}")
    
    df = spark.read.csv(
        data_path,
        header=True,
        inferSchema=True,
        nullValue="null",
        nanValue="NaN"
    )
    
    row_count = df.count()
    logger.info(f"Loaded {row_count:,} rows with {len(df.columns)} columns")
    
    return df


def clean_data(df, logger: logging.Logger):
    """Clean and preprocess the data."""
    logger.info("Starting data cleaning...")
    
    # Remove rows with null type (data quality issue)
    df_clean = df.filter(col("type").isNotNull())
    df_clean = df_clean.filter((col("type") == "Movie") | (col("type") == "TV Show"))
    
    # Clean release_year - convert to integer
    df_clean = df_clean.withColumn(
        "release_year_clean",
        when(col("release_year").rlike(r"^\d{4}$"), 
             col("release_year").cast(IntegerType())).otherwise(None)
    )
    
    # Clean date_added
    df_clean = df_clean.withColumn(
        "date_added_clean",
        to_date(col("date_added"), "MMMM d, yyyy")
    )
    
    # Extract year and month from date_added
    df_clean = df_clean.withColumn("year_added", year(col("date_added_clean")))
    df_clean = df_clean.withColumn("month_added", month(col("date_added_clean")))
    
    # Clean duration - extract numeric value
    df_clean = df_clean.withColumn(
        "duration_minutes",
        when(col("type") == "Movie",
             regexp_replace(col("duration"), " min", "").cast(IntegerType()))
        .otherwise(None)
    )
    
    df_clean = df_clean.withColumn(
        "duration_seasons",
        when(col("type") == "TV Show",
             regexp_replace(col("duration"), " Season.*", "").cast(IntegerType()))
        .otherwise(None)
    )
    
    # Clean country - take first country if multiple
    df_clean = df_clean.withColumn(
        "primary_country",
        trim(regexp_replace(col("country"), ",.*", ""))
    )
    
    final_count = df_clean.count()
    logger.info(f"Data cleaning complete: {final_count:,} rows retained")
    
    return df_clean


def perform_eda(df, output_dir: str, logger: logging.Logger):
    """Perform comprehensive exploratory data analysis."""
    logger.info("Starting EDA...")
    
    # 1. Content type distribution
    type_dist = df.groupBy("type").count().orderBy(col("count").desc())
    logger.info("Content Type Distribution:")
    type_dist.show(truncate=False)
    
    # 2. Top countries
    top_countries = df.filter(col("primary_country").isNotNull()) \
        .groupBy("primary_country").count() \
        .orderBy(col("count").desc())
    logger.info("Top 10 Countries:")
    top_countries.show(10, truncate=False)
    
    # 3. Release year trends
    year_trends = df.filter(col("release_year_clean").isNotNull()) \
        .groupBy("release_year_clean").count() \
        .orderBy(col("release_year_clean").desc())
    logger.info("Release Year Trends (Top 10):")
    year_trends.show(10, truncate=False)
    
    # 4. Rating distribution
    rating_dist = df.filter(col("rating").isNotNull()) \
        .groupBy("rating").count() \
        .orderBy(col("count").desc())
    logger.info("Rating Distribution:")
    rating_dist.show(truncate=False)
    
    # 5. Content added by year
    added_by_year = df.filter(col("year_added").isNotNull()) \
        .groupBy("year_added").count() \
        .orderBy(col("year_added").desc())
    logger.info("Content Added by Year (Top 10):")
    added_by_year.show(10, truncate=False)
    
    # 6. Top genres (from listed_in)
    from pyspark.sql.functions import explode, split
    genres = df.filter(col("listed_in").isNotNull()) \
        .select(explode(split(col("listed_in"), ", ")).alias("genre")) \
        .groupBy("genre").count() \
        .orderBy(col("count").desc())
    logger.info("Top 10 Genres:")
    genres.show(10, truncate=False)
    
    # 7. Movie duration statistics
    duration_stats = df.filter(col("duration_minutes").isNotNull()) \
        .select(
            avg("duration_minutes").alias("avg_duration"),
            col("duration_minutes").alias("min_duration"),
            col("duration_minutes").alias("max_duration")
        )
    logger.info("Movie Duration Statistics:")
    duration_stats.show(truncate=False)
    
    # 8. TV Show seasons statistics
    seasons_stats = df.filter(col("duration_seasons").isNotNull()) \
        .groupBy("duration_seasons").count() \
        .orderBy(col("count").desc())
    logger.info("TV Show Seasons Distribution:")
    seasons_stats.show(truncate=False)
    
    logger.info("EDA completed")


def run_benchmarks(spark: SparkSession, df, output_dir: str, logger: logging.Logger):
    """Run performance benchmarks comparing Spark vs Pandas."""
    logger.info("Starting performance benchmarks...")
    
    # Convert to Pandas for comparison (only for small dataset)
    pandas_df = df.toPandas()
    
    benchmark = PerformanceBenchmark(spark, logger)
    
    # Benchmark 1: GroupBy aggregation
    benchmark.benchmark_groupby_aggregation(
        df, pandas_df, "type", "release_year_clean", "count"
    )
    
    # Benchmark 2: Complex filter
    conditions = {"type": "Movie", "rating": "TV-MA"}
    benchmark.benchmark_complex_filter(df, pandas_df, conditions)
    
    # Benchmark 3: String operations
    benchmark.benchmark_string_operations(df, pandas_df, "description")
    
    # Print and save results
    benchmark.print_summary_table()
    
    results_file = os.path.join(output_dir, "reports", "benchmark_results.json")
    benchmark.save_results(results_file)
    
    logger.info(f"Benchmarks completed. Results saved to {results_file}")


def run_ml_recommendations(spark: SparkSession, df, output_dir: str, logger: logging.Logger):
    """Run ML-based content recommendations."""
    logger.info("Starting ML recommendation pipeline...")
    
    # Filter data with descriptions
    df_with_desc = df.filter(col("description").isNotNull())
    
    # Initialize recommender
    recommender = ContentRecommender(
        spark,
        text_column="description",
        id_column="show_id",
        title_column="title",
        logger=logger
    )
    
    # Fit the model
    recommender.fit(df_with_desc)
    
    # Get recommendations for a sample title
    sample_title = df_with_desc.filter(col("type") == "Movie").select("show_id").first()
    
    if sample_title:
        sample_id = sample_title[0]
        recommendations = recommender.get_similar_items(sample_id, num_recommendations=5)
        
        logger.info(f"\nRecommendations for show_id={sample_id}:")
        for i, rec in enumerate(recommendations, 1):
            logger.info(f"  {i}. {rec['title']} (similarity: {rec['similarity_score']:.3f})")
    
    # Get recommendations by query text
    query = "A documentary about technology and social media"
    query_recs = recommender.recommend_by_text(query, num_recommendations=5)
    
    logger.info(f"\nRecommendations for query: '{query}'")
    for i, rec in enumerate(query_recs, 1):
        logger.info(f"  {i}. {rec['title']} (similarity: {rec['similarity_score']:.3f})")
    
    logger.info("ML recommendations completed")


def export_to_postgres(df, logger: logging.Logger):
    """Export data to PostgreSQL."""
    logger.info("Starting PostgreSQL export...")
    
    # Initialize exporter
    exporter = PostgresExporter(
        df.sql_ctx.sparkSession,
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "netflix_db"),
        username=os.getenv("POSTGRES_USER", "netflix"),
        password=os.getenv("POSTGRES_PASSWORD", "netflix"),
        logger=logger
    )
    
    # Test connection
    if not exporter.test_connection():
        logger.warning("PostgreSQL connection failed. Skipping export.")
        return
    
    # Create summary tables
    created_tables = exporter.create_summary_tables(df, prefix="netflix")
    
    logger.info(f"Exported to {len(created_tables)} tables:")
    for table, count in created_tables.items():
        logger.info(f"  - {table}: {count:,} rows")


def main():
    """Main execution function."""
    # Setup logging
    log_file = os.path.join("outputs", "netflix_analysis.log")
    ensure_directory("outputs")
    logger = setup_logging(log_level="INFO", log_file=log_file)
    
    logger.info("=" * 80)
    logger.info("NETFLIX EDA - LARGE SCALE DISTRIBUTED DATA PROCESSING")
    logger.info("Apache Spark + PySpark + MLlib + PostgreSQL")
    logger.info("=" * 80)
    logger.info(f"Started at: {datetime.now().isoformat()}")
    
    try:
        # Create Spark session
        spark = create_spark_session(
            app_name="Netflix EDA Analysis",
            memory="2g"
        )
        logger.info(f"Spark Version: {spark.version}")
        
        # Setup output directories
        output_dir = ensure_directory("outputs")
        ensure_directory(os.path.join(output_dir, "reports"))
        ensure_directory(os.path.join(output_dir, "visualizations"))
        
        # Load data
        data_path = os.path.join("data", "netflix_titles.csv")
        df = load_data(spark, data_path, logger)
        
        # Generate data quality report
        logger.info("\n--- DATA QUALITY ANALYSIS ---")
        quality_analyzer = DataQualityAnalyzer(spark, logger)
        quality_report = quality_analyzer.generate_full_report(df, "netflix_titles")
        
        # Print quality summary
        quality_text = quality_analyzer.generate_summary_text(quality_report)
        logger.info("\n" + quality_text)
        
        # Save quality report
        quality_json = os.path.join(output_dir, "reports", "data_quality_report.json")
        quality_report.to_json(quality_json)
        logger.info(f"Data quality report saved to: {quality_json}")
        
        # Clean data
        logger.info("\n--- DATA CLEANING ---")
        df_clean = clean_data(df, logger)
        
        # Perform EDA
        logger.info("\n--- EXPLORATORY DATA ANALYSIS ---")
        perform_eda(df_clean, output_dir, logger)
        
        # Run ML recommendations
        logger.info("\n--- MACHINE LEARNING RECOMMENDATIONS ---")
        run_ml_recommendations(spark, df_clean, output_dir, logger)
        
        # Run benchmarks
        logger.info("\n--- PERFORMANCE BENCHMARKS ---")
        run_benchmarks(spark, df_clean, output_dir, logger)
        
        # Export to PostgreSQL
        logger.info("\n--- POSTGRESQL EXPORT ---")
        export_to_postgres(df_clean, logger)
        
        # Save cleaned data
        output_path = os.path.join("data", "processed", "cleaned_netflix_data")
        df_clean.write.mode("overwrite").option("header", "true").csv(output_path)
        logger.info(f"Cleaned data saved to: {output_path}")
        
        logger.info("\n" + "=" * 80)
        logger.info("ANALYSIS COMPLETED SUCCESSFULLY")
        logger.info("=" * 80)
        logger.info(f"Completed at: {datetime.now().isoformat()}")
        
    except Exception as e:
        logger.error(f"Analysis failed: {str(e)}", exc_info=True)
        raise
    
    finally:
        # Stop Spark session
        if 'spark' in locals():
            spark.stop()
            logger.info("Spark session stopped")


if __name__ == "__main__":
    main()
