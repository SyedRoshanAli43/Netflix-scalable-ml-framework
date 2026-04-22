"""
PostgreSQL Export Module using Spark JDBC.

Provides utilities for exporting Spark DataFrames to PostgreSQL
database using JDBC connectors with support for various write modes.
"""

import logging
from typing import Optional, Dict, Any, List

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col


class PostgresExporter:
    """
    PostgreSQL data exporter using Spark JDBC connector.
    
    This class handles exporting Spark DataFrames to PostgreSQL with
    proper connection management and error handling.
    """
    
    def __init__(
        self,
        spark: SparkSession,
        host: str = "localhost",
        port: int = 5432,
        database: str = "netflix_db",
        username: str = "netflix",
        password: str = "netflix",
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize the PostgreSQL Exporter.
        
        Args:
            spark: Active SparkSession
            host: PostgreSQL host address
            port: PostgreSQL port
            database: Database name
            username: Database username
            password: Database password
            logger: Optional logger instance
        """
        self.spark = spark
        self.host = host
        self.port = port
        self.database = database
        self.username = username
        self.password = password
        self.logger = logger or logging.getLogger(__name__)
        
        # Build JDBC URL
        self.jdbc_url = f"jdbc:postgresql://{host}:{port}/{database}"
        
        # Connection properties
        self.connection_properties = {
            "user": username,
            "password": password,
            "driver": "org.postgresql.Driver"
        }
        
        self.logger.info(f"PostgreSQL Exporter initialized: {host}:{port}/{database}")
    
    def export_dataframe(
        self,
        df: DataFrame,
        table_name: str,
        mode: str = "overwrite",
        batch_size: int = 1000
    ) -> None:
        """
        Export a DataFrame to PostgreSQL.
        
        Args:
            df: DataFrame to export
            table_name: Target table name
            mode: Write mode (overwrite, append, ignore, error)
            batch_size: JDBC batch size for writes
        """
        self.logger.info(f"Exporting DataFrame to table '{table_name}' (mode: {mode})...")
        
        try:
            # Write to PostgreSQL
            df.write \
                .format("jdbc") \
                .option("url", self.jdbc_url) \
                .option("dbtable", table_name) \
                .option("user", self.username) \
                .option("password", self.password) \
                .option("driver", "org.postgresql.Driver") \
                .option("batchsize", str(batch_size)) \
                .mode(mode) \
                .save()
            
            row_count = df.count()
            self.logger.info(f"Successfully exported {row_count:,} rows to '{table_name}'")
            
        except Exception as e:
            self.logger.error(f"Failed to export to '{table_name}': {str(e)}")
            raise
    
    def read_from_table(self, table_name: str) -> DataFrame:
        """
        Read data from a PostgreSQL table.
        
        Args:
            table_name: Table name to read from
            
        Returns:
            DataFrame with table data
        """
        self.logger.info(f"Reading from table '{table_name}'...")
        
        try:
            df = self.spark.read \
                .format("jdbc") \
                .option("url", self.jdbc_url) \
                .option("dbtable", table_name) \
                .option("user", self.username) \
                .option("password", self.password) \
                .option("driver", "org.postgresql.Driver") \
                .load()
            
            row_count = df.count()
            self.logger.info(f"Successfully read {row_count:,} rows from '{table_name}'")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to read from '{table_name}': {str(e)}")
            raise
    
    def export_with_schema_evolution(
        self,
        df: DataFrame,
        table_name: str,
        schema_mapping: Optional[Dict[str, str]] = None
    ) -> None:
        """
        Export with custom schema mapping for type conversions.
        
        Args:
            df: DataFrame to export
            table_name: Target table name
            schema_mapping: Optional dict mapping column names to SQL types
        """
        self.logger.info(f"Exporting with schema evolution to '{table_name}'...")
        
        # Apply schema mapping if provided
        if schema_mapping:
            df_to_export = df
            for col_name, sql_type in schema_mapping.items():
                # Cast columns to appropriate types
                if col_name in df.columns:
                    df_to_export = df_to_export.withColumn(
                        col_name,
                        col(col_name).cast(sql_type)
                    )
        else:
            df_to_export = df
        
        self.export_dataframe(df_to_export, table_name)
    
    def create_summary_tables(
        self,
        df: DataFrame,
        prefix: str = "netflix"
    ) -> Dict[str, int]:
        """
        Create multiple summary tables for analysis.
        
        Args:
            df: Source DataFrame
            prefix: Table name prefix
            
        Returns:
            Dictionary with row counts for each created table
        """
        from pyspark.sql.functions import count, avg, max, min
        
        self.logger.info("Creating summary tables...")
        
        created_tables = {}
        
        # 1. Full content table
        full_table = f"{prefix}_content"
        self.export_dataframe(df, full_table)
        created_tables[full_table] = df.count()
        
        # 2. Content type summary
        type_summary = df.groupBy("type").agg(
            count("*").alias("count"),
            avg("release_year").alias("avg_release_year")
        )
        type_table = f"{prefix}_type_summary"
        self.export_dataframe(type_summary, type_table)
        created_tables[type_table] = type_summary.count()
        
        # 3. Country summary
        country_summary = df.filter(col("country").isNotNull()) \
            .groupBy("country").count() \
            .orderBy(col("count").desc())
        country_table = f"{prefix}_country_summary"
        self.export_dataframe(country_summary, country_table)
        created_tables[country_table] = country_summary.count()
        
        # 4. Rating distribution
        rating_summary = df.filter(col("rating").isNotNull()) \
            .groupBy("rating").count() \
            .orderBy(col("count").desc())
        rating_table = f"{prefix}_rating_summary"
        self.export_dataframe(rating_summary, rating_table)
        created_tables[rating_table] = rating_summary.count()
        
        # 5. Year trends
        year_summary = df.filter(col("release_year").isNotNull()) \
            .groupBy("release_year").count() \
            .orderBy(col("release_year").desc())
        year_table = f"{prefix}_year_summary"
        self.export_dataframe(year_summary, year_table)
        created_tables[year_table] = year_summary.count()
        
        self.logger.info(f"Created {len(created_tables)} summary tables")
        
        return created_tables
    
    def test_connection(self) -> bool:
        """
        Test database connection.
        
        Returns:
            True if connection successful, False otherwise
        """
        try:
            # Try to read from a system table
            test_df = self.spark.read \
                .format("jdbc") \
                .option("url", self.jdbc_url) \
                .option("dbtable", "(SELECT 1 as test) as t") \
                .option("user", self.username) \
                .option("password", self.password) \
                .option("driver", "org.postgresql.Driver") \
                .load()
            
            test_df.count()
            self.logger.info("Database connection test successful")
            return True
            
        except Exception as e:
            self.logger.error(f"Database connection test failed: {str(e)}")
            return False
    
    def get_table_info(self) -> List[Dict[str, Any]]:
        """
        Get information about existing tables in the database.
        
        Returns:
            List of table information dictionaries
        """
        query = """
            SELECT 
                table_name,
                (SELECT COUNT(*) FROM information_schema.columns c 
                 WHERE c.table_name = t.table_name) as column_count
            FROM information_schema.tables t
            WHERE table_schema = 'public'
        """
        
        try:
            df = self.spark.read \
                .format("jdbc") \
                .option("url", self.jdbc_url) \
                .option("dbtable", f"({query}) as table_info") \
                .option("user", self.username) \
                .option("password", self.password) \
                .option("driver", "org.postgresql.Driver") \
                .load()
            
            return [row.asDict() for row in df.collect()]
            
        except Exception as e:
            self.logger.error(f"Failed to get table info: {str(e)}")
            return []
