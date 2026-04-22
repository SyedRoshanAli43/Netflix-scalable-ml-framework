#!/usr/bin/env python3
"""
Simple runner script for Netflix EDA Analysis.
This script executes the full analysis pipeline and captures all output.
"""

import sys
import os
import subprocess
import datetime
import json

# Create results directory
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
results_dir = f"outputs/run_results_{timestamp}"
os.makedirs(results_dir, exist_ok=True)
os.makedirs(f"{results_dir}/logs", exist_ok=True)
os.makedirs(f"{results_dir}/data", exist_ok=True)

print("="*80)
print("NETFLIX EDA ANALYSIS RUNNER")
print("="*80)
print(f"Timestamp: {datetime.datetime.now().isoformat()}")
print(f"Results will be saved to: {results_dir}")
print("="*80)

# Check for PySpark
try:
    import pyspark
    print(f"✓ PySpark found (version: {pyspark.__version__})")
    pyspark_available = True
except ImportError:
    print("✗ PySpark not found. Please install with: pip install pyspark")
    pyspark_available = False

# Check for data file
data_file = "data/netflix_titles.csv"
if os.path.exists(data_file):
    print(f"✓ Data file found: {data_file}")
    with open(data_file, 'r') as f:
        lines = len(f.readlines()) - 1  # Subtract header
    print(f"  Contains {lines} records")
else:
    print(f"✗ Data file not found: {data_file}")

# Summary of what will be executed
print("\n" + "="*80)
print("ANALYSIS PIPELINE COMPONENTS")
print("="*80)
components = [
    "1. Data Quality Analysis - Missing values, duplicates, statistics",
    "2. Data Cleaning - Type filtering, year parsing, duration extraction",
    "3. Exploratory Data Analysis - Distributions, trends, patterns",
    "4. ML Recommendations - TF-IDF content-based similarity",
    "5. Performance Benchmarks - Spark vs Pandas comparison",
    "6. PostgreSQL Export - Data warehouse integration",
]

for comp in components:
    print(f"  {comp}")

# Create execution summary
summary = {
    "run_timestamp": datetime.datetime.now().isoformat(),
    "results_directory": results_dir,
    "pyspark_available": pyspark_available,
    "data_file": data_file,
    "data_file_exists": os.path.exists(data_file),
    "components": components,
    "instructions": {
        "local_run": "python3 src/netflix_analysis.py",
        "docker_run": "docker-compose up -d && docker-compose exec spark-master /opt/spark/bin/spark-submit --driver-memory 2G --executor-memory 2G --jars /opt/spark/jars/postgresql-42.7.1.jar /opt/spark/work-dir/src/netflix_analysis.py",
        "tests": "pytest tests/ -v",
        "jupyter": "jupyter notebook notebooks/"
    }
}

# Save summary
summary_file = f"{results_dir}/run_summary.json"
with open(summary_file, 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\n✓ Run summary saved to: {summary_file}")

# If PySpark is available, run the analysis
if pyspark_available and os.path.exists(data_file):
    print("\n" + "="*80)
    print("EXECUTING ANALYSIS PIPELINE")
    print("="*80)
    
    # Run the analysis and capture output
    log_file = f"{results_dir}/logs/analysis.log"
    
    try:
        # Change to project root
        os.chdir('/Users/syedroshanalishah/Desktop/netflix-eda-spark-main')
        
        # Execute analysis
        result = subprocess.run(
            [sys.executable, '-u', 'src/netflix_analysis.py'],
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout
        )
        
        # Save output
        with open(log_file, 'w') as f:
            f.write("STDOUT:\n")
            f.write(result.stdout)
            f.write("\n\nSTDERR:\n")
            f.write(result.stderr)
            f.write(f"\n\nReturn Code: {result.returncode}")
        
        if result.returncode == 0:
            print("✓ Analysis completed successfully!")
            print(f"  Log saved to: {log_file}")
        else:
            print(f"✗ Analysis failed with return code: {result.returncode}")
            print(f"  Check log: {log_file}")
            
    except subprocess.TimeoutExpired:
        print("✗ Analysis timed out after 5 minutes")
    except Exception as e:
        print(f"✗ Error running analysis: {e}")
else:
    print("\n" + "="*80)
    print("MANUAL EXECUTION REQUIRED")
    print("="*80)
    print("\nTo run the analysis, use one of these methods:")
    print("\n1. LOCAL (requires PySpark installed):")
    print("   python3 src/netflix_analysis.py")
    print("\n2. DOCKER (recommended):")
    print("   docker-compose up -d")
    print("   docker-compose exec spark-master /opt/spark/bin/spark-submit \\")
    print("     --driver-memory 2G --executor-memory 2G \\")
    print("     --jars /opt/spark/jars/postgresql-42.7.1.jar \\")
    print("     /opt/spark/work-dir/src/netflix_analysis.py")
    print("\n3. JUPYTER NOTEBOOK:")
    print("   jupyter notebook notebooks/netflix_eda_analysis.ipynb")
    print("\n4. RUN TESTS:")
    print("   pytest tests/ -v")

print("\n" + "="*80)
print("PROJECT STRUCTURE")
print("="*80)
print("""
netflix-eda-spark-main/
├── README.md                    # Comprehensive documentation
├── src/                         # Source code
│   ├── netflix_analysis.py      # Main pipeline
│   ├── data_quality.py          # Quality reports
│   ├── ml_recommender.py        # ML recommendations
│   ├── performance_benchmark.py # Benchmarks
│   ├── postgres_export.py       # JDBC export
│   └── utils.py                 # Utilities
├── tests/                       # Unit tests (19 tests)
├── notebooks/                   # Jupyter notebook
├── data/                        # Dataset
├── outputs/                     # Generated results
└── config/                      # Configuration files
""")

print("="*80)
print(f"✓ Setup complete! Results directory: {results_dir}")
print("="*80)
