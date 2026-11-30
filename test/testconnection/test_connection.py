# Databricks notebook source

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

spark.sql("""
    SELECT
        current_catalog() AS catalog_name,
        current_schema() AS schema_name,
        current_timestamp() AS connection_time
""").show(truncate=False)
# COMMAND ----------
