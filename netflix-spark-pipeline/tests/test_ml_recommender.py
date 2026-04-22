"""
Unit tests for ML Recommender module.

Tests the ContentRecommender class and TF-IDF pipeline.
"""

import pytest
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType

from ml_recommender import ContentRecommender


@pytest.fixture(scope="session")
def spark():
    """Create a Spark session for testing."""
    spark = SparkSession.builder \
        .appName("Test ML Recommender") \
        .master("local[2]") \
        .config("spark.sql.shuffle.partitions", "2") \
        .getOrCreate()
    
    yield spark
    
    spark.stop()


@pytest.fixture
def sample_movies_df(spark):
    """Create a sample DataFrame with movie descriptions."""
    data = [
        ("s1", "The Matrix", "A computer hacker learns about the true nature of reality and joins a rebellion against machines."),
        ("s2", "Inception", "A thief who steals corporate secrets through dream-sharing technology is given the inverse task."),
        ("s3", "Interstellar", "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival."),
        ("s4", "The Dark Knight", "When the menace known as the Joker wreaks havoc and chaos on the people of Gotham."),
        ("s5", "Pulp Fiction", "The lives of two mob hitmen, a boxer, and others intertwine in four tales of violence and redemption."),
    ]
    
    schema = StructType([
        StructField("show_id", StringType(), False),
        StructField("title", StringType(), False),
        StructField("description", StringType(), True),
    ])
    
    return spark.createDataFrame(data, schema)


@pytest.fixture
def recommender(spark):
    """Create a ContentRecommender instance."""
    return ContentRecommender(
        spark,
        text_column="description",
        id_column="show_id",
        title_column="title",
        num_features=100,
        logger=None
    )


class TestContentRecommender:
    """Tests for ContentRecommender class."""
    
    def test_build_pipeline(self, recommender):
        """Test building the TF-IDF pipeline."""
        pipeline = recommender.build_pipeline()
        assert pipeline is not None
        assert len(pipeline.getStages()) == 4  # tokenizer, remover, hashingTF, idf
    
    def test_fit(self, recommender, sample_movies_df):
        """Test fitting the recommender model."""
        recommender.fit(sample_movies_df)
        
        assert recommender.fitted_pipeline is not None
        assert recommender.lsh_model is not None
        assert recommender.df_transformed is not None
    
    def test_get_similar_items(self, recommender, sample_movies_df):
        """Test getting similar items."""
        recommender.fit(sample_movies_df)
        
        # Get recommendations for first movie
        recommendations = recommender.get_similar_items("s1", num_recommendations=3)
        
        assert len(recommendations) > 0
        assert len(recommendations) <= 3
        
        # Check recommendation structure
        for rec in recommendations:
            assert "show_id" in rec
            assert "title" in rec
            assert "similarity_score" in rec
            assert isinstance(rec["similarity_score"], float)
    
    def test_get_similar_items_not_found(self, recommender, sample_movies_df):
        """Test getting recommendations for non-existent item."""
        recommender.fit(sample_movies_df)
        
        recommendations = recommender.get_similar_items("non_existent", num_recommendations=3)
        assert len(recommendations) == 0
    
    def test_recommend_by_text(self, recommender, sample_movies_df):
        """Test getting recommendations by custom text."""
        recommender.fit(sample_movies_df)
        
        query_text = "space exploration and futuristic technology"
        recommendations = recommender.recommend_by_text(query_text, num_recommendations=3)
        
        assert len(recommendations) > 0
        assert len(recommendations) <= 3
        
        # Check recommendation structure
        for rec in recommendations:
            assert "show_id" in rec
            assert "title" in rec
            assert "similarity_score" in rec
    
    def test_fit_without_null_descriptions(self, recommender, spark):
        """Test that fitting excludes rows with null descriptions."""
        data = [
            ("s1", "Movie A", "Description of movie A"),
            ("s2", "Movie B", None),  # Null description
            ("s3", "Movie C", "Description of movie C"),
        ]
        
        schema = StructType([
            StructField("show_id", StringType(), False),
            StructField("title", StringType(), False),
            StructField("description", StringType(), True),
        ])
        
        df_with_nulls = spark.createDataFrame(data, schema)
        
        recommender.fit(df_with_nulls)
        
        # Should have fitted successfully, excluding the null row
        assert recommender.fitted_pipeline is not None
    
    def test_recommendations_exclude_self(self, recommender, sample_movies_df):
        """Test that recommendations don't include the query item."""
        recommender.fit(sample_movies_df)
        
        recommendations = recommender.get_similar_items("s1", num_recommendations=5)
        
        # Check that s1 is not in recommendations
        show_ids = [rec["show_id"] for rec in recommendations]
        assert "s1" not in show_ids


class TestContentRecommenderErrorHandling:
    """Tests for error handling in ContentRecommender."""
    
    def test_get_similar_items_before_fit(self, recommender):
        """Test error when getting recommendations before fitting."""
        with pytest.raises(ValueError, match="Model must be fitted"):
            recommender.get_similar_items("s1", num_recommendations=3)
    
    def test_recommend_by_text_before_fit(self, recommender):
        """Test error when recommending by text before fitting."""
        with pytest.raises(ValueError, match="Model must be fitted"):
            recommender.recommend_by_text("some query", num_recommendations=3)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
