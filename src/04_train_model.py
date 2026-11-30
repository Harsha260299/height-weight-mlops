# Databricks notebook source

# ==========================================================
# 1. IMPORT REQUIRED LIBRARIES
# ==========================================================

import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from mlflow.models import infer_signature


# ==========================================================
# 2. CONFIGURATION
# ==========================================================

source_table = "mlops.gold.height_weight"

experiment_name = "/Shared/height_weight_mlops"

random_state = 42

# Explicit MLflow configuration for Databricks
mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")

# Disable automatic logging
mlflow.autolog(disable=True)

# Create or select MLflow experiment
mlflow.set_experiment(experiment_name)

print("MLflow version:", mlflow.__version__)
print("Tracking URI:", mlflow.get_tracking_uri())
print("Registry URI:", mlflow.get_registry_uri())


# ==========================================================
# 3. READ GOLD DATA
# ==========================================================

gold_df = spark.table(source_table)

# Convert Spark DataFrame into Pandas DataFrame
# Sort by record_id to ensure reproducible splitting

pdf = (
    gold_df
    .orderBy("record_id")
    .select("height_cm", "weight_kg")
    .toPandas()
)

print("Total records:", len(pdf))


# ==========================================================
# 4. DEFINE FEATURES AND TARGET
# ==========================================================

# Independent variable
X = pdf[["height_cm"]]

# Dependent variable
y = pdf["weight_kg"]


# ==========================================================
# 5. TRAIN, VALIDATION AND TEST SPLIT
# ==========================================================

# Training: 70%
# Remaining: 30%

X_train, X_remaining, y_train, y_remaining = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=random_state
)

# Validation: 15%
# Testing: 15%

X_val, X_test, y_val, y_test = train_test_split(
    X_remaining,
    y_remaining,
    test_size=0.50,
    random_state=random_state
)

print("\nDataset Distribution")

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))


# ==========================================================
# 6. DEFINE PERFORMANCE MEASUREMENT FUNCTION
# ==========================================================

def evaluate_model(y_actual, y_predicted):

    mae = mean_absolute_error(
        y_actual,
        y_predicted
    )

    mse = mean_squared_error(
        y_actual,
        y_predicted
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_actual,
        y_predicted
    )

    return {
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "r2": float(r2)
    }


# ==========================================================
# 7. DEFINE BASELINE AND CANDIDATE MODELS
# ==========================================================

models = {

    # Baseline model
    "linear_regression": LinearRegression(),

    # Performance improvement candidate
    "polynomial_regression": Pipeline([

        (
            "polynomial_features",
            PolynomialFeatures(
                degree=2,
                include_bias=False
            )
        ),

        (
            "regression",
            LinearRegression()
        )
    ])
}

results = []


# ==========================================================
# 8. START MLFLOW EXPERIMENT
# ==========================================================

with mlflow.start_run(
    run_name="regression_model_comparison"
) as run:

    # ------------------------------------------------------
    # 8.1 Log experiment parameters
    # ------------------------------------------------------

    mlflow.log_params({

        "source_table": source_table,

        "feature": "height_cm",
        "target": "weight_kg",

        "random_state": random_state,

        "training_percentage": 70,
        "validation_percentage": 15,
        "testing_percentage": 15,

        "training_records": len(X_train),
        "validation_records": len(X_val),
        "testing_records": len(X_test),

        "polynomial_degree": 2,

        "selection_metric": "validation_rmse"
    })


    # ======================================================
    # 9. MODEL TRAINING AND VALIDATION
    # ======================================================

    for model_name, model in models.items():

        print("\nTraining model:", model_name)

        # Train model using training dataset
        model.fit(X_train, y_train)

        # Training predictions
        train_predictions = model.predict(X_train)

        # Validation predictions
        val_predictions = model.predict(X_val)


        # --------------------------------------------------
        # 9.1 Measure training performance
        # --------------------------------------------------

        train_metrics = evaluate_model(
            y_train,
            train_predictions
        )


        # --------------------------------------------------
        # 9.2 Measure validation performance
        # --------------------------------------------------

        val_metrics = evaluate_model(
            y_val,
            val_predictions
        )


        # --------------------------------------------------
        # 9.3 Log training metrics to MLflow
        # --------------------------------------------------

        mlflow.log_metrics({

            f"{model_name}_train_{key}": value

            for key, value in train_metrics.items()
        })


        # --------------------------------------------------
        # 9.4 Log validation metrics to MLflow
        # --------------------------------------------------

        mlflow.log_metrics({

            f"{model_name}_val_{key}": value

            for key, value in val_metrics.items()
        })


        # --------------------------------------------------
        # 9.5 Store model comparison results
        # --------------------------------------------------

        results.append({

            "model": model_name,

            "train_mae": train_metrics["mae"],
            "train_mse": train_metrics["mse"],
            "train_rmse": train_metrics["rmse"],
            "train_r2": train_metrics["r2"],

            "validation_mae": val_metrics["mae"],
            "validation_mse": val_metrics["mse"],
            "validation_rmse": val_metrics["rmse"],
            "validation_r2": val_metrics["r2"]
        })

        print("Training RMSE:", train_metrics["rmse"])
        print("Validation RMSE:", val_metrics["rmse"])
        print("Validation R2:", val_metrics["r2"])


    # ======================================================
    # 10. MODEL PERFORMANCE COMPARISON
    # ======================================================

    results_df = pd.DataFrame(results)

    print("\nModel Performance Comparison")

    display(results_df)


    # ======================================================
    # 11. PERFORMANCE IMPROVEMENT MEASUREMENT
    # ======================================================

    baseline_rmse = results[0]["validation_rmse"]

    candidate_rmse = results[1]["validation_rmse"]

    improvement_pct = (
        (
            baseline_rmse - candidate_rmse
        ) / baseline_rmse
    ) * 100 if baseline_rmse > 0 else 0.0

    mlflow.log_metrics({

        "baseline_validation_rmse": baseline_rmse,

        "candidate_validation_rmse": candidate_rmse,

        "candidate_improvement_pct": improvement_pct
    })

    print("\nPerformance Improvement")

    print("Baseline RMSE:", baseline_rmse)

    print("Candidate RMSE:", candidate_rmse)

    print("Improvement percentage:", improvement_pct)

    if improvement_pct > 0:

        print("Candidate model improved performance")

    elif improvement_pct < 0:

        print("Baseline model performs better")

    else:

        print("No performance improvement")


    # ======================================================
    # 12. SELECT BEST MODEL
    # ======================================================

    best_result = min(
        results,
        key=lambda result: result["validation_rmse"]
    )

    best_model_name = best_result["model"]

    best_model = models[best_model_name]

    mlflow.log_param(
        "selected_model",
        best_model_name
    )

    mlflow.log_metrics({

        "selected_validation_mae":
            best_result["validation_mae"],

        "selected_validation_mse":
            best_result["validation_mse"],

        "selected_validation_rmse":
            best_result["validation_rmse"],

        "selected_validation_r2":
            best_result["validation_r2"]
    })

    print("\nSelected Best Model:", best_model_name)


    # ======================================================
    # 13. LOG MODEL COMPARISON ARTIFACT
    # ======================================================

    mlflow.log_table(
        data=results_df,
        artifact_file="model_comparison.json"
    )


    # ======================================================
    # 14. PRESERVE UNTOUCHED TEST DATASET
    # ======================================================

    test_data = X_test.assign(
        weight_kg=y_test
    ).reset_index(drop=True)

    mlflow.log_table(
        data=test_data,
        artifact_file="test_data.json"
    )


    # ======================================================
    # 15. GENERATE MODEL SIGNATURE
    # ======================================================

    signature = infer_signature(

        X_train,

        best_model.predict(X_train)
    )


    # ======================================================
    # 16. LOG BEST MODEL TO MLFLOW
    # ======================================================

    # Support both MLflow 2.x and MLflow 3.x

    if int(mlflow.__version__.split(".")[0]) >= 3:

        model_args = {
            "name": "weight_prediction_model"
        }

    else:

        model_args = {
            "artifact_path": "weight_prediction_model"
        }

    model_info = mlflow.sklearn.log_model(

        sk_model=best_model,

        signature=signature,

        input_example=X_train.head(5),

        **model_args
    )

    run_id = run.info.run_id

    model_uri = model_info.model_uri

    mlflow.log_param(
        "selected_model_uri",
        model_uri
    )


# ==========================================================
# 17. FINAL EXECUTION SUMMARY
# ==========================================================

print("\n" + "=" * 60)

print("MODEL TRAINING AND VALIDATION COMPLETED")

print("=" * 60)

print("Training Records:", len(X_train))

print("Validation Records:", len(X_val))

print("Testing Records:", len(X_test))

print("Baseline RMSE:", baseline_rmse)

print("Candidate RMSE:", candidate_rmse)

print("Performance Improvement (%):", improvement_pct)

print("Selected Model:", best_model_name)

print("Selected Model RMSE:", best_result["validation_rmse"])

print("Selected Model R2:", best_result["validation_r2"])

print("MLflow Run ID:", run_id)

print("Model URI:", model_uri)

print("=" * 60)

# Pass training outputs to downstream tasks

dbutils.jobs.taskValues.set(
    key="run_id",
    value=run_id
)

dbutils.jobs.taskValues.set(
    key="model_uri",
    value=model_uri
)