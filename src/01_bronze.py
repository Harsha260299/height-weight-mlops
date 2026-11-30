# Databricks notebook source

from pyspark.sql.functions import current_timestamp, lit

# Source and target
source_path = "/Volumes/mlops/raw/source_files/weight-height.csv"
target_table = "mlops.bronze.height_weight"

# Read source dataset
df = (
    spark.read
    .format("csv")
    .option("header", True)
    .option("inferSchema", False)
    .load(source_path)
)

# Standardize column names
df = (
    df.withColumnRenamed("Index", "record_id")
      .withColumnRenamed("Height(Inches)", "height_inches")
      .withColumnRenamed("Weight(Pounds)", "weight_pounds")
)

# Add ingestion metadata
bronze_df = (
    df.withColumn("ingestion_timestamp", current_timestamp())
      .withColumn("source_file", lit(source_path))
)

# Write into managed Delta table
(
    bronze_df.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(target_table)
)

print("Bronze ingestion completed successfully")

bronze_df = spark.table("mlops.bronze.height_weight")

display(bronze_df.limit(5))

bronze_df.printSchema()

print("Bronze record count:", bronze_df.count())