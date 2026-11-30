# Databricks notebook source

# ==========================================================
# 1. IMPORT LIBRARIES
# ==========================================================

import os

# Use Databricks SDK for Unity Catalog artifact uploads
# Resolves the previous S3 AccessDenied issue

os.environ[
    "MLFLOW_USE_DATABRICKS_SDK_MODEL_ARTIFACTS_REPO_FOR_UC"
] = "True"

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from packaging.version import Version
from mlflow.tracking import MlflowClient


# ==========================================================
# 2. VERIFY MLFLOW VERSION
# ==========================================================

print("MLflow Version:", mlflow.__version__)
print("MLflow Installation Path:", mlflow.__file__)

# MLflow 3.x is required for our new logged model URI

if Version(mlflow.__version__) < Version("3.0.0"):

    raise RuntimeError(
        "MLflow 3.x is required for this workflow. "
        "Configure the same MLflow version used by "
        "the train_model task."
    )

print("MLflow compatibility check: PASSED")


# ==========================================================
# 3. CONFIGURE MLFLOW
# ==========================================================

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")

registered_model_name = (
    "mlops.models.weight_prediction_model"
)

client = MlflowClient()

print("Tracking URI:", mlflow.get_tracking_uri())
print("Registry URI:", mlflow.get_registry_uri())
print("SDK Artifact Repository: Enabled")


# ==========================================================
# 4. RECEIVE RUN ID FROM LAKEFLOW JOB
# ==========================================================

# Lakeflow passes the Run ID from evaluate_model.
# The default is retained for manual execution.

dbutils.widgets.text(
    "run_id",
    "0dd6b3471708466dbdbb8b9523975552"
)

run_id = dbutils.widgets.get("run_id")

if not run_id.strip():

    raise RuntimeError(
        "MLflow Run ID is missing."
    )

print("Received MLflow Run ID:", run_id)


# ==========================================================
# 5. RETRIEVE TRAINING RUN
# ==========================================================

run = client.get_run(run_id)

model_uri = run.data.params["selected_model_uri"]

selected_model = run.data.params["selected_model"]

quality_gate_status = run.data.tags.get(
    "quality_gate_status",
    "NOT_EVALUATED"
)

evaluation_status = run.data.tags.get(
    "evaluation_status",
    "NOT_COMPLETED"
)

print("Model URI:", model_uri)
print("Selected Model:", selected_model)
print("Quality Gate:", quality_gate_status)
print("Evaluation Status:", evaluation_status)


# ==========================================================
# 6. VERIFY MODEL QUALITY GATE
# ==========================================================

if (
    quality_gate_status != "PASSED"
    or evaluation_status != "completed"
):

    raise RuntimeError(
        "Model registration blocked. "
        "The model has not passed evaluation."
    )

print("Model approval verified")


# ==========================================================
# 7. RETRIEVE MODEL PERFORMANCE METRICS
# ==========================================================

test_mae = run.data.metrics["test_mae"]
test_mse = run.data.metrics["test_mse"]
test_rmse = run.data.metrics["test_rmse"]
test_r2 = run.data.metrics["test_r2"]

training_records = run.data.params["training_records"]

validation_records = run.data.params["validation_records"]

testing_records = run.data.params["testing_records"]

print("\nModel Performance")

print("Test MAE:", test_mae)
print("Test MSE:", test_mse)
print("Test RMSE:", test_rmse)
print("Test R2:", test_r2)


# ==========================================================
# 8. VALIDATE SOURCE MODEL ARTIFACTS
# ==========================================================

# Download model artifacts before creating a UC model version.
# Supports MLflow 3 models:/m-... URI format.

print("\nValidating source model artifacts")
print("Source Model URI:", model_uri)

try:

    artifact_path = mlflow.artifacts.download_artifacts(
        artifact_uri=model_uri
    )

    print("Model artifacts downloaded successfully")
    print("Artifact Path:", artifact_path)

except Exception as error:

    raise RuntimeError(
        f"Unable to download source model artifacts: {model_uri}. "
        "Model registration has been blocked."
    ) from error


# ==========================================================
# 9. REGISTER MODEL IN UNITY CATALOG
# ==========================================================

print("\nRegistering model in Unity Catalog")

registered_model = mlflow.register_model(

    model_uri=model_uri,

    name=registered_model_name,

    await_registration_for=300
)

model_version = registered_model.version

print("Model registration request completed")
print("Registered Model:", registered_model_name)
print("Registered Version:", model_version)


# ==========================================================
# 10. VERIFY MODEL REGISTRATION STATUS
# ==========================================================

model_details = client.get_model_version(

    name=registered_model_name,

    version=model_version
)

print("Model Status:", model_details.status)

if model_details.status != "READY":

    raise RuntimeError(
        f"Model version {model_version} is not ready. "
        f"Current Status: {model_details.status}"
    )

registered_uri = (
    f"models:/{registered_model_name}/{model_version}"
)

print("Registered Model URI:", registered_uri)


# ==========================================================
# 11. LOAD REGISTERED MODEL
# ==========================================================

loaded_model = mlflow.sklearn.load_model(
    registered_uri
)

print("Registered model loaded successfully")


# ==========================================================
# 12. MODEL SMOKE TEST
# ==========================================================

sample_input = pd.DataFrame({

    "height_cm": [
        165.0,
        170.0,
        175.0,
        180.0
    ]
})

sample_predictions = loaded_model.predict(
    sample_input
)

# Verify prediction quality

if (
    len(sample_predictions) != len(sample_input)
    or not np.isfinite(sample_predictions).all()
    or not (sample_predictions > 0).all()
):

    raise RuntimeError(
        "Model smoke test failed. "
        "Invalid predictions detected."
    )

prediction_df = sample_input.copy()

prediction_df["predicted_weight_kg"] = (
    sample_predictions
)

print("\nModel Smoke Test Results")

display(prediction_df)

print("Smoke Test: PASSED")


# ==========================================================
# 13. ADD MODEL VERSION TAGS
# ==========================================================

model_tags = {

    "algorithm": selected_model,

    "quality_gate": quality_gate_status,

    "training_run_id": run_id,

    "test_mae": str(test_mae),

    "test_mse": str(test_mse),

    "test_rmse": str(test_rmse),

    "test_r2": str(test_r2),

    "source_table": "mlops.gold.height_weight",

    "smoke_test": "PASSED",

    "environment": "dev"
}

for key, value in model_tags.items():

    client.set_model_version_tag(

        name=registered_model_name,

        version=model_version,

        key=key,

        value=value
    )

print("Model version tags added successfully")


# ==========================================================
# 14. ADD MODEL VERSION DESCRIPTION
# ==========================================================

description = f"""
Height and Weight Prediction Model

Algorithm: {selected_model}

Input Feature: height_cm
Output: Predicted weight in kilograms

Source Table: mlops.gold.height_weight

Dataset Distribution:

Training Records: {training_records}
Validation Records: {validation_records}
Testing Records: {testing_records}

Model Performance:

Test MAE: {test_mae:.6f}
Test MSE: {test_mse:.6f}
Test RMSE: {test_rmse:.6f}
Test R2: {test_r2:.6f}

Quality Gate: {quality_gate_status}

Smoke Test: PASSED

MLflow Version: {mlflow.__version__}

Training Run ID: {run_id}

Source Model URI: {model_uri}

Purpose: Educational Data Engineering and MLOps project.
"""

client.update_model_version(

    name=registered_model_name,

    version=model_version,

    description=description
)

print("Model description updated successfully")


# ==========================================================
# 15. CHECK EXISTING CHAMPION ALIAS
# ==========================================================

model_metadata = client.get_registered_model(
    registered_model_name
)

existing_aliases = model_metadata.aliases or {}

champion_exists = any(

    alias.lower() == "champion"

    for alias in existing_aliases
)

# Assign Champion only if no Champion currently exists

if not champion_exists:

    client.set_registered_model_alias(

        name=registered_model_name,

        alias="Champion",

        version=model_version
    )

    print("Champion alias assigned successfully")

else:

    print("Existing Champion alias retained")
    print(
        "New model requires Champion-Challenger "
        "comparison before promotion."
    )


# ==========================================================
# 16. VERIFY CHAMPION MODEL
# ==========================================================

champion_model = client.get_model_version_by_alias(

    name=registered_model_name,

    alias="Champion"
)

champion_version = champion_model.version

champion_uri = (
    f"models:/{registered_model_name}@Champion"
)

print("Champion Version:", champion_version)
print("Champion Model URI:", champion_uri)


# ==========================================================
# 17. PUBLISH LAKEFLOW JOB TASK VALUES
# ==========================================================

task_values = {

    "run_id": run_id,

    "registered_model_name": registered_model_name,

    "model_version": str(model_version),

    "champion_version": str(champion_version),

    "registered_model_uri": registered_uri,

    "champion_model_uri": champion_uri
}

for key, value in task_values.items():

    dbutils.jobs.taskValues.set(

        key=key,

        value=value
    )

print("Lakeflow task values published successfully")


# ==========================================================
# 18. FINAL EXECUTION SUMMARY
# ==========================================================

print("\n" + "=" * 60)

print("MODEL REGISTRATION COMPLETED SUCCESSFULLY")

print("=" * 60)

print("MLflow Version:", mlflow.__version__)

print("Registered Model:", registered_model_name)

print("Registered Version:", model_version)

print("Champion Version:", champion_version)

print("Model Status:", model_details.status)

print("Algorithm:", selected_model)

print("Training Records:", training_records)

print("Validation Records:", validation_records)

print("Testing Records:", testing_records)

print("Test MAE:", test_mae)

print("Test MSE:", test_mse)

print("Test RMSE:", test_rmse)

print("Test R2:", test_r2)

print("Quality Gate:", quality_gate_status)

print("Smoke Test: PASSED")

print("MLflow Run ID:", run_id)

print("Source Model URI:", model_uri)

print("Registered Model URI:", registered_uri)

print("Champion Model URI:", champion_uri)

print("=" * 60)