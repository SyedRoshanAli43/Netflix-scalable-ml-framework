"""
Content-Based Recommendation System using Spark MLlib.

Implements TF-IDF vectorization and Cosine Similarity for content recommendations
based on Netflix title descriptions.
"""

import logging
from typing import List, Tuple, Optional, Dict, Any
import numpy as np

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, udf, lit, explode
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, ArrayType

from pyspark.ml.feature import (
    Tokenizer, StopWordsRemover, HashingTF, IDF,
    Normalizer, BucketedRandomProjectionLSH
)
from pyspark.ml import Pipeline
from pyspark.ml.linalg import DenseVector


class ContentRecommender:
    """
    Content-based recommendation system using TF-IDF and Cosine Similarity.
    
    This class implements a complete ML pipeline for finding similar Netflix titles
    based on their descriptions using Spark MLlib.
    """
    
    def __init__(
        self,
        spark: SparkSession,
        text_column: str = "description",
        id_column: str = "show_id",
        title_column: str = "title",
        num_features: int = 1000,
        min_doc_freq: int = 2,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize the Content Recommender.
        
        Args:
            spark: Active SparkSession
            text_column: Column containing text to analyze
            id_column: Unique identifier column
            title_column: Title/name column
            num_features: Number of features for HashingTF
            min_doc_freq: Minimum document frequency for IDF
            logger: Optional logger instance
        """
        self.spark = spark
        self.text_column = text_column
        self.id_column = id_column
        self.title_column = title_column
        self.num_features = num_features
        self.min_doc_freq = min_doc_freq
        self.logger = logger or logging.getLogger(__name__)
        
        # Pipeline components
        self.tokenizer = None
        self.remover = None
        self.hashing_tf = None
        self.idf = None
        self.pipeline = None
        self.lsh_model = None
        self.fitted_pipeline = None
        
    def build_pipeline(self) -> Pipeline:
        """
        Build the TF-IDF pipeline.
        
        Returns:
            Unfitted Spark ML Pipeline
        """
        self.logger.info("Building TF-IDF pipeline...")
        
        # Tokenization
        self.tokenizer = Tokenizer(
            inputCol=self.text_column,
            outputCol="words"
        )
        
        # Stop word removal
        self.remover = StopWordsRemover(
            inputCol="words",
            outputCol="filtered_words"
        )
        
        # Hashing TF
        self.hashing_tf = HashingTF(
            inputCol="filtered_words",
            outputCol="raw_features",
            numFeatures=self.num_features
        )
        
        # IDF
        self.idf = IDF(
            inputCol="raw_features",
            outputCol="features",
            minDocFreq=self.min_doc_freq
        )
        
        # Build pipeline
        stages = [self.tokenizer, self.remover, self.hashing_tf, self.idf]
        self.pipeline = Pipeline(stages=stages)
        
        self.logger.info("Pipeline built successfully")
        
        return self.pipeline
    
    def fit(self, df: DataFrame) -> 'ContentRecommender':
        """
        Fit the recommendation model on the input data.
        
        Args:
            df: Input DataFrame with text descriptions
            
        Returns:
            Self (fitted recommender)
        """
        self.logger.info(f"Fitting recommender on {df.count()} records...")
        
        # Filter out null descriptions
        df_clean = df.filter(col(self.text_column).isNotNull())
        
        # Build and fit pipeline
        if self.pipeline is None:
            self.build_pipeline()
        
        self.fitted_pipeline = self.pipeline.fit(df_clean)
        
        # Transform data to get features
        df_transformed = self.fitted_pipeline.transform(df_clean)
        
        # Build LSH model for approximate nearest neighbors
        self.logger.info("Building LSH model for similarity search...")
        
        brp = BucketedRandomProjectionLSH(
            inputCol="features",
            outputCol="hashes",
            bucketLength=2.0,
            numHashTables=3
        )
        
        self.lsh_model = brp.fit(df_transformed)
        self.df_transformed = df_transformed
        
        self.logger.info("Recommender fitted successfully")
        
        return self
    
    def get_similar_items(
        self,
        item_id: str,
        num_recommendations: int = 5,
        dist_threshold: float = 1.0
    ) -> List[Dict[str, Any]]:
        """
        Get similar items for a given item ID.
        
        Args:
            item_id: ID of the item to find similar items for
            num_recommendations: Number of recommendations to return
            dist_threshold: Distance threshold for similarity
            
        Returns:
            List of dictionaries containing similar items and similarity scores
        """
        if self.lsh_model is None:
            raise ValueError("Model must be fitted before getting recommendations")
        
        # Get the item's features
        item_data = self.df_transformed.filter(col(self.id_column) == item_id)
        
        if item_data.count() == 0:
            self.logger.warning(f"Item {item_id} not found in dataset")
            return []
        
        item_key = item_data.select("features").collect()[0][0]
        
        # Find approximate nearest neighbors
        similar_items = self.lsh_model.approxNearestNeighbors(
            self.df_transformed,
            item_key,
            num_recommendations + 1,  # +1 to exclude the item itself
            distCol="similarity_score"
        )
        
        # Filter out the query item and convert to list
        similar_items = similar_items.filter(col(self.id_column) != item_id)
        
        # Collect results
        results = []
        for row in similar_items.collect():
            results.append({
                "show_id": row[self.id_column],
                "title": row[self.title_column],
                "similarity_score": float(row["similarity_score"]),
                "description": row[self.text_column][:200] + "..." if row[self.text_column] else ""
            })
        
        return results[:num_recommendations]
    
    def recommend_by_text(
        self,
        query_text: str,
        num_recommendations: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Get recommendations based on custom query text.
        
        Args:
            query_text: Custom text to find similar content
            num_recommendations: Number of recommendations to return
            
        Returns:
            List of dictionaries containing recommended items
        """
        if self.fitted_pipeline is None:
            raise ValueError("Model must be fitted before getting recommendations")
        
        # Create a single-row DataFrame with query text
        query_df = self.spark.createDataFrame([
            ("query_item", query_text)
        ], [self.id_column, self.text_column])
        
        # Transform query through pipeline
        query_transformed = self.fitted_pipeline.transform(query_df)
        query_key = query_transformed.select("features").collect()[0][0]
        
        # Find similar items
        similar_items = self.lsh_model.approxNearestNeighbors(
            self.df_transformed,
            query_key,
            num_recommendations,
            distCol="similarity_score"
        )
        
        # Collect results
        results = []
        for row in similar_items.collect():
            results.append({
                "show_id": row[self.id_column],
                "title": row[self.title_column],
                "similarity_score": float(row["similarity_score"]),
                "description": row[self.text_column][:200] + "..." if row[self.text_column] else ""
            })
        
        return results
    
    def get_content_clusters(self, n_clusters: int = 10) -> DataFrame:
        """
        Perform basic clustering on content (placeholder for K-Means implementation).
        
        Args:
            n_clusters: Number of clusters to form
            
        Returns:
            DataFrame with cluster assignments
        """
        from pyspark.ml.clustering import KMeans
        
        self.logger.info(f"Performing K-Means clustering with {n_clusters} clusters...")
        
        kmeans = KMeans(
            k=n_clusters,
            seed=42,
            featuresCol="features",
            predictionCol="cluster"
        )
        
        model = kmeans.fit(self.df_transformed)
        clustered = model.transform(self.df_transformed)
        
        self.logger.info("Clustering completed")
        
        return clustered.select(
            self.id_column,
            self.title_column,
            "cluster",
            self.text_column
        )
    
    def save_model(self, path: str) -> None:
        """
        Save the fitted pipeline and LSH model.
        
        Args:
            path: Base path for saving models
        """
        if self.fitted_pipeline:
            pipeline_path = f"{path}/pipeline"
            self.fitted_pipeline.write().overwrite().save(pipeline_path)
            self.logger.info(f"Pipeline saved to {pipeline_path}")
        
        if self.lsh_model:
            lsh_path = f"{path}/lsh_model"
            self.lsh_model.write().overwrite().save(lsh_path)
            self.logger.info(f"LSH model saved to {lsh_path}")
    
    def load_model(self, path: str) -> 'ContentRecommender':
        """
        Load a saved pipeline and LSH model.
        
        Args:
            path: Base path where models are saved
            
        Returns:
            Self with loaded models
        """
        from pyspark.ml import PipelineModel
        from pyspark.ml.feature import BucketedRandomProjectionLSHModel
        
        pipeline_path = f"{path}/pipeline"
        lsh_path = f"{path}/lsh_model"
        
        self.fitted_pipeline = PipelineModel.load(pipeline_path)
        self.lsh_model = BucketedRandomProjectionLSHModel.load(lsh_path)
        
        self.logger.info(f"Models loaded from {path}")
        
        return self
