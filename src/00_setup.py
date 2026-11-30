# Databricks notebook source

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# Create catalog
spark.sql("CREATE CATALOG IF NOT EXISTS mlops")

# Create schemas
spark.sql("CREATE SCHEMA IF NOT EXISTS mlops.raw")
spark.sql("CREATE SCHEMA IF NOT EXISTS mlops.bronze")
spark.sql("CREATE SCHEMA IF NOT EXISTS mlops.silver")
spark.sql("CREATE SCHEMA IF NOT EXISTS mlops.gold")
spark.sql("CREATE SCHEMA IF NOT EXISTS mlops.models")

# Create managed volume
spark.sql("""
    CREATE VOLUME IF NOT EXISTS mlops.raw.source_files
""")

# Verify schemas
spark.sql("SHOW SCHEMAS IN mlops").show()

# Verify volume
spark.sql("SHOW VOLUMES IN mlops.raw").show()

print("Unity Catalog setup completed successfully")

file_path = "/Volumes/mlops/raw/source_files/weight-height.csv"

df = spark.read \
    .option("header", True) \
    .csv(file_path)

df.show(5)
df.printSchema()

print("Total records:", df.count())
