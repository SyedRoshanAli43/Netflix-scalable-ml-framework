# Dockerfile for Netflix EDA Spark Project
# Multi-stage build for optimized image size

# Stage 1: Base Spark Image
FROM apache/spark-py:v3.5.0 as base

USER root

# Install system dependencies
RUN apt-get update && apt-get install -y \
    wget \
    curl \
    postgresql-client \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Stage 2: Dependencies
FROM base as dependencies

# Set working directory
WORKDIR /opt/spark/work-dir

# Install Python dependencies
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Download PostgreSQL JDBC driver
RUN wget -O /opt/spark/jars/postgresql-42.7.1.jar \
    https://jdbc.postgresql.org/download/postgresql-42.7.1.jar

# Stage 3: Application
FROM dependencies as application

# Copy source code
COPY src/ ./src/
COPY tests/ ./tests/
COPY config/ ./config/
COPY data/ ./data/
COPY notebooks/ ./notebooks/

# Create output directories
RUN mkdir -p outputs/reports outputs/visualizations

# Set environment variables
ENV PYTHONPATH=/opt/spark/work-dir
ENV PYSPARK_PYTHON=python3
ENV PYSPARK_DRIVER_PYTHON=python3
ENV SPARK_HOME=/opt/spark

# Create non-root user for security
RUN useradd -m -u 1000 sparkuser && \
    chown -R sparkuser:sparkuser /opt/spark/work-dir

USER sparkuser

# Default command
CMD ["/opt/spark/bin/spark-submit", \
     "--driver-memory", "2G", \
     "--executor-memory", "2G", \
     "--jars", "/opt/spark/jars/postgresql-42.7.1.jar", \
     "src/netflix_analysis.py"]
