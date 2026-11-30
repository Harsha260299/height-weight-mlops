# Databricks notebook source

from pyspark.sql.functions import col, current_timestamp

# Source and target tables
source_table = "mlops.silver.height_weight"
target_table = "mlops.gold.height_weight"

# Read Silver table
silver_df = spark.table(source_table)

# Feature preparation
gold_df = (
    silver_df
    .withColumn("height_cm", col("height_inches") * 2.54)
    .withColumn("weight_kg", col("weight_pounds") * 0.45359237)
    .select(
        "record_id",
        "height_cm",
        "weight_kg"
    )
    .withColumn(
        "gold_processed_timestamp",
        current_timestamp()
    )
)

# Write Gold Delta table
(
    gold_df.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(target_table)
)

print("Gold transformation completed successfully")

gold_df = spark.table(target_table)

display(gold_df.limit(5))

gold_df.printSchema()

print("Silver record count:", silver_df.count())
print("Gold record count:", gold_df.count())