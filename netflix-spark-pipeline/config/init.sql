-- PostgreSQL Initialization Script for Netflix EDA Project
-- Creates schema and initial tables

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create schema
CREATE SCHEMA IF NOT EXISTS netflix;

-- Main content table
CREATE TABLE IF NOT EXISTS netflix.netflix_content (
    show_id VARCHAR(20) PRIMARY KEY,
    type VARCHAR(20),
    title VARCHAR(500),
    director VARCHAR(500),
    cast_members TEXT,
    country VARCHAR(200),
    date_added DATE,
    release_year INTEGER,
    rating VARCHAR(10),
    duration VARCHAR(50),
    listed_in TEXT,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Content type summary
CREATE TABLE IF NOT EXISTS netflix.netflix_type_summary (
    type VARCHAR(20) PRIMARY KEY,
    count INTEGER,
    avg_release_year NUMERIC(10,2),
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Country summary
CREATE TABLE IF NOT EXISTS netflix.netflix_country_summary (
    country VARCHAR(200) PRIMARY KEY,
    count INTEGER,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Rating summary
CREATE TABLE IF NOT EXISTS netflix.netflix_rating_summary (
    rating VARCHAR(10) PRIMARY KEY,
    count INTEGER,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Year summary
CREATE TABLE IF NOT EXISTS netflix.netflix_year_summary (
    release_year INTEGER PRIMARY KEY,
    count INTEGER,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Benchmark results table
CREATE TABLE IF NOT EXISTS netflix.benchmark_results (
    id SERIAL PRIMARY KEY,
    operation VARCHAR(100),
    dataset_size INTEGER,
    spark_time NUMERIC(10,4),
    pandas_time NUMERIC(10,4),
    speedup NUMERIC(10,2),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Create indexes for performance
CREATE INDEX IF NOT EXISTS idx_content_type ON netflix.netflix_content(type);
CREATE INDEX IF NOT EXISTS idx_content_country ON netflix.netflix_content(country);
CREATE INDEX IF NOT EXISTS idx_content_year ON netflix.netflix_content(release_year);
CREATE INDEX IF NOT EXISTS idx_content_rating ON netflix.netflix_content(rating);

-- Grant permissions
GRANT ALL PRIVILEGES ON SCHEMA netflix TO netflix;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA netflix TO netflix;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA netflix TO netflix;
