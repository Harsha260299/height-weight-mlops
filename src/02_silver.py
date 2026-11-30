# Databricks notebook source

from pyspark.sql.functions import col, current_timestamp

# Source and target tables
source_table = "mlops.bronze.height_weight"
target_table = "mlops.silver.height_weight"

# Read Bronze table
bronze_df = spark.table(source_table)

# Datatype conversion
silver_df = (
    bronze_df
    .withColumn("record_id", col("record_id").try_cast("int"))
    .withColumn("height_inches", col("height_inches").try_cast("double"))
    .withColumn("weight_pounds", col("weight_pounds").try_cast("double"))
)

# Remove null values
silver_df = silver_df.dropna(
    subset=["record_id", "height_inches", "weight_pounds"]
)

# Validate height and weight
silver_df = silver_df.filter(
    (col("record_id") > 0) &
    (col("height_inches") > 0) &
    (col("weight_pounds") > 0)
)

# Remove duplicate records
silver_df = silver_df.dropDuplicates(
    ["record_id", "height_inches", "weight_pounds"]
)

# Add processing metadata
silver_df = silver_df.withColumn(
    "silver_processed_timestamp",
    current_timestamp()
)

# Write Silver Delta table
(
    silver_df.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable(target_table)
)

print("Silver transformation completed successfully")

silver_df = spark.table(target_table)

display(silver_df.limit(5))

silver_df.printSchema()

bronze_count = bronze_df.count()
silver_count = silver_df.count()

print("Bronze record count:", bronze_count)
print("Silver record count:", silver_count)
print("Rejected or duplicate records:", bronze_count - silver_count)