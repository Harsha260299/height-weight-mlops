# Databricks notebook source

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")
mlflow.autolog(disable=True)

# Manual execution default.
# Lakeflow Jobs will override this parameter later.

dbutils.widgets.text(
    "run_id",
    "0dd6b3471708466dbdbb8b9523975552"
)

run_id = dbutils.widgets.get("run_id")

# Model acceptance thresholds

max_rmse = 5.0
min_r2 = 0.20


# ==========================================================
# 2. RETRIEVE TRAINING RUN
# ==========================================================

training_run = mlflow.get_run(run_id)

model_uri = training_run.data.params[
    "selected_model_uri"
]

selected_model = training_run.data.params[
    "selected_model"
]

validation_rmse = training_run.data.metrics[
    "selected_validation_rmse"
]

print("Run ID:", run_id)
print("Model URI:", model_uri)
print("Selected model:", selected_model)


# ==========================================================
# 3. LOAD TRAINED MODEL
# ==========================================================

model = mlflow.sklearn.load_model(model_uri)

print("Model loaded successfully")


# ==========================================================
# 4. LOAD UNTOUCHED TEST DATASET
# ==========================================================

client = mlflow.tracking.MlflowClient()

test_data = client.load_table(
    experiment_id=training_run.info.experiment_id,
    artifact_file="test_data.json",
    run_ids=[run_id]
)

expected_count = int(
    training_run.data.params["testing_records"]
)

assert len(test_data) == expected_count, (
    "Test dataset record count mismatch"
)

print("Test records:", len(test_data))

X_test = test_data[["height_cm"]]

y_test = test_data["weight_kg"]


# ==========================================================
# 5. MODEL PREDICTION
# ==========================================================

y_pred = model.predict(X_test)


# ==========================================================
# 6. PERFORMANCE MEASUREMENT
# ==========================================================

mae = float(
    mean_absolute_error(y_test, y_pred)
)

mse = float(
    mean_squared_error(y_test, y_pred)
)

rmse = float(np.sqrt(mse))

r2 = float(
    r2_score(y_test, y_pred)
)

metrics = {
    "test_mae": mae,
    "test_mse": mse,
    "test_rmse": rmse,
    "test_r2": r2
}

print("\nFinal Test Performance")

for metric, value in metrics.items():

    print(f"{metric}: {value:.6f}")


# ==========================================================
# 7. VALIDATION VS TEST PERFORMANCE
# ==========================================================

comparison_df = pd.DataFrame({

    "dataset": [
        "Validation",
        "Testing"
    ],

    "rmse": [
        validation_rmse,
        rmse
    ],

    "r2": [
        training_run.data.metrics[
            "selected_validation_r2"
        ],
        r2
    ]
})

display(comparison_df)


# ==========================================================
# 8. MODEL QUALITY GATE
# ==========================================================

quality_gate_passed = (
    rmse <= max_rmse
    and r2 >= min_r2
)

quality_gate_status = (
    "PASSED"
    if quality_gate_passed
    else "FAILED"
)

print("\nQuality Gate:", quality_gate_status)


# ==========================================================
# 9. LOG FINAL TEST METRICS TO MLFLOW
# ==========================================================

with mlflow.start_run(run_id=run_id):

    mlflow.log_metrics(metrics)

    mlflow.log_metric(
        "acceptance_max_rmse",
        max_rmse
    )

    mlflow.log_metric(
        "acceptance_min_r2",
        min_r2
    )

    mlflow.set_tag(
        "quality_gate_status",
        quality_gate_status
    )

    mlflow.set_tag(
        "evaluation_status",
        "completed"
    )


# ==========================================================
# 10. ACTUAL VS PREDICTED WEIGHT
# ==========================================================

prediction_df = pd.DataFrame({

    "height_cm": X_test["height_cm"].to_numpy(),

    "actual_weight_kg": y_test.to_numpy(),

    "predicted_weight_kg": y_pred,

    "prediction_error_kg":
        y_test.to_numpy() - y_pred
})

display(prediction_df.head(20))


# ==========================================================
# 11. FINAL EXECUTION SUMMARY
# ==========================================================

print("\n" + "=" * 60)

print("MODEL TESTING COMPLETED")

print("=" * 60)

print("Model:", selected_model)

print("Testing Records:", len(X_test))

print("Validation RMSE:", validation_rmse)

print("Test MAE:", mae)

print("Test MSE:", mse)

print("Test RMSE:", rmse)

print("Test R2:", r2)

print("Quality Gate:", quality_gate_status)

print("MLflow Run ID:", run_id)

print("=" * 60)


# ==========================================================
# 12. ENFORCE MODEL REGISTRATION DEPENDENCY
# ==========================================================

if not quality_gate_passed:

    raise RuntimeError(
        "Model failed the performance quality gate. "
        "Model registration is blocked."
    )

# Pass results to downstream Lakeflow Job tasks

dbutils.jobs.taskValues.set(
    key="run_id",
    value=run_id
)

dbutils.jobs.taskValues.set(
    key="model_uri",
    value=model_uri
)

print("Model approved for registration")
