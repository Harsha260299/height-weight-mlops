# Height–Weight Prediction | Databricks MLOps

An end-to-end **data engineering and MLOps learning project** built with Azure Databricks, PySpark, Delta Lake, Unity Catalog, scikit-learn, MLflow, Databricks Jobs, and Databricks Asset Bundles.

The project ingests a height–weight CSV dataset into a **Bronze → Silver → Gold** architecture, trains and compares regression models, evaluates the selected model against test-set quality thresholds, and registers approved models in the Unity Catalog Model Registry. A separate serving configuration demonstrates online inference.

> **Scope:** Educational capstone, not a clinically valid weight-estimation tool or a production-ready predictive service. Height alone explains only a portion of weight variation.

## Architecture

```text
Height–Weight CSV (Unity Catalog volume)
                 |
                 v
        Bronze Delta table
     Raw values + ingestion metadata
                 |
                 v
        Silver Delta table
   Type casting, validation, deduplication
                 |
                 v
         Gold Delta table
     height_cm and weight_kg features
                 |
                 v
      Model training (scikit-learn)
      Linear vs polynomial regression
                 |
                 v
       MLflow experiment tracking
     Validation RMSE selects the model
                 |
                 v
        Holdout test evaluation
      RMSE / R² acceptance gate
                 |
          [if passed]
                 v
       Unity Catalog Model Registry
       Champion alias (if absent)
                 |
                 v
      Model Serving (separate setup)
        REST / dataframe_records
```

**Orchestration:** The committed `databricks.yml` runs six dependent tasks: `bronze_ingestion → silver_transformation → gold_transformation → train_model → evaluate_model → register_model`. **Serving deployment is not a task in the committed bundle**; `serving_endpoint.json` provides a separate endpoint configuration.

## Technology stack

| Layer | Technology |
| --- | --- |
| Storage and governance | Unity Catalog volumes, managed Delta tables |
| Data engineering | Azure Databricks, PySpark, Spark SQL |
| Transformations | Bronze / Silver / Gold medallion architecture |
| ML | Python, pandas, scikit-learn, linear regression, degree-2 polynomial regression |
| Experiment tracking | MLflow |
| Model management | MLflow Registry in Unity Catalog, model versions and Champion alias |
| Orchestration and deployment | Databricks Jobs, Databricks Asset Bundles, Databricks CLI |
| Inference | Databricks Model Serving (separate endpoint configuration) |

## Dataset and preparation

The project uses a **25,000-row height–weight CSV dataset**. The source is expected at:

```text
/Volumes/mlops/raw/source_files/weight-height.csv
```

The CSV includes `Index`, `Height(Inches)`, and `Weight(Pounds)`.

| Layer | Table | What it does |
| --- | --- | --- |
| Bronze | `mlops.bronze.height_weight` | Reads CSV as strings, renames source columns, records source file and ingestion timestamp. |
| Silver | `mlops.silver.height_weight` | Safely casts numeric columns, filters invalid/null/nonpositive values, removes duplicates. |
| Gold | `mlops.gold.height_weight` | Converts inches to centimeters and pounds to kilograms; prepares the model feature and target. |

Gold model input: **`height_cm`**. Prediction target: **`weight_kg`**.

The current notebooks use **overwrite-mode Delta writes**, making this a batch demonstration rather than a streaming or incremental CDC solution.

## Model training and evaluation

The training notebook creates a reproducible 70% / 15% / 15% train, validation, and holdout-test split (random state 42).

| Model | Approach |
| --- | --- |
| Baseline | `LinearRegression` |
| Candidate | `PolynomialFeatures(degree=2)` + `LinearRegression` |

The model with the **lowest validation RMSE** is selected. The holdout test dataset is not used to choose between candidates. MLflow records parameters, training and validation metrics, comparison results, a stored test dataset, and the selected model artifact.

Before registration, `src/05_evaluate_model.py` enforces **both** test conditions:

- Test RMSE **≤ 5.0 kg**
- Test R² **≥ 0.20**

If either fails, the workflow raises an error and blocks model registration.

### Example results from the completed capstone run

| Metric | Approximate value |
| --- | ---: |
| Total dataset | 25,000 rows |
| Training / validation / testing | 17,500 / 3,750 / 3,750 |
| Baseline validation RMSE | 4.5887 kg |
| Polynomial candidate validation RMSE | 4.5897 kg |
| Selected model | Linear regression (lower validation RMSE) |
| Final test RMSE | 4.5737 kg |
| Final test MAE | 3.6225 kg |
| Final test R² | 0.2646 |

These are **historical example results**, not guaranteed outcomes of a fresh run. The R² value indicates limited explanatory power, so predictions should not be treated as individualized health estimates.

MLflow experiment: `/Shared/height_weight_mlops`.

## Repository layout

```text
height-weight-mlops/
├── databricks.yml              # Asset Bundle and six-task job
├── resources/
│   └── ml_workflow.yml         # Alternative job resource definition
├── src/
│   ├── 00_setup.py             # Unity Catalog schemas and source volume
│   ├── 01_bronze.py            # CSV to Bronze Delta
│   ├── 02_silver.py            # Validation / cleansing / deduplication
│   ├── 03_gold.py              # Unit conversion and ML features
│   ├── 04_train_model.py       # Train, compare and log models
│   ├── 05_evaluate_model.py    # Test-set evaluation and quality gate
│   └── 06_register_model.py    # Register, smoke-test and tag model
├── prediction_request.json    # Example online prediction payload
├── serving_endpoint.json      # Separate serving endpoint configuration
├── pyproject.toml
├── uv.lock
└── test/
```

## Getting started

### 1. Prerequisites

- An Azure Databricks workspace with **Unity Catalog** enabled.
- Permissions to create the `mlops` catalog, schemas, volume, Delta tables, and registered model.
- A Databricks compute environment supporting the notebooks' dependencies, including **MLflow 3.x** for the registration notebook.
- The [Databricks CLI](https://docs.databricks.com/dev-tools/cli/index.html) configured with workspace authentication.
- The source CSV, using the expected column names. The dataset is **not stored in this repository**.

### 2. Clone the project

```bash
git clone https://github.com/Harsha260299/height-weight-mlops.git
cd height-weight-mlops
```

### 3. Configure your workspace

The `dev` target in `databricks.yml` currently contains an environment-specific workspace host and a CLI profile named `ML_DEV`. **Replace these with your own** workspace host and profile before deploying.

Authenticate with your own workspace profile (for example):

```bash
databricks auth login --host https://<your-workspace-host> --profile ML_DEV
```

Make sure you have a compute setup suitable for notebook tasks. Depending on your Databricks environment, you may need to add a job cluster / serverless configuration and compatible Python dependencies.

### 4. Set up Unity Catalog and upload the data

Run `src/00_setup.py` interactively in Databricks to create the `mlops` catalog, the `raw`, `bronze`, `silver`, `gold`, and `models` schemas, and the `mlops.raw.source_files` volume.

Upload `weight-height.csv` into that volume **before executing the final data-read statements in the setup notebook**.

Expected source path:

```text
/Volumes/mlops/raw/source_files/weight-height.csv
```

### 5. Validate and deploy the bundle

```bash
databricks bundle validate -t dev
databricks bundle deploy -t dev
databricks bundle run height_weight_job -t dev
```

The job passes the MLflow run ID between notebook tasks through Databricks task values. Inspect the job run and MLflow experiment for logs, metrics, and the selected model.

### 6. Review the registered model

If the evaluation gate passes, the registration task creates a model version under:

```text
mlops.models.weight_prediction_model
```

It verifies registration readiness, loads the registered model, runs a four-row smoke test, and writes model metadata and metrics as tags. The script assigns the **`Champion` alias only if none exists**; it does not automatically replace an existing Champion. In the demonstrated environment, the serving configuration references **version 5**.

## Optional: online serving

`serving_endpoint.json` contains an example Databricks Model Serving configuration:

- Endpoint: `weight-prediction-endpoint`
- Registered model: `mlops.models.weight_prediction_model`
- Configured version: `5`
- Workload: CPU, Small, scale to zero enabled

**Serving is a separate manual/API step**, not automatically deployed by the six-task bundle. Update the model version in the configuration if your latest approved model has a different version, then create or update the endpoint using Databricks Model Serving.

An example payload is already provided in `prediction_request.json`:

```json
{
  "dataframe_records": [
    {"height_cm": 165.0},
    {"height_cm": 170.0},
    {"height_cm": 175.0},
    {"height_cm": 180.0}
  ]
}
```

If the endpoint is available and you have an authorized Databricks token, you can query it through the supported Databricks serving endpoint API. Do not commit credentials or access tokens.

## MLOps concepts demonstrated

1. **Reproducible data preparation** using managed Delta tables and a medallion architecture.
2. **Model comparison** on validation data, with an untouched test set for final evaluation.
3. **Experiment tracking and lineage** through MLflow run IDs, logged metrics, model artifacts, and registration metadata.
4. **Automated quality gate** that blocks registration if model quality is below specified thresholds.
5. **Model versioning and controlled promotion** using Unity Catalog and a Champion alias.
6. **Workflow-as-code** through a Databricks Asset Bundle and dependent notebook tasks.
7. **Separate model inference configuration** using Databricks Model Serving.

## Notes and limitations

- This is a **single-workspace development capstone**; the repository does not currently implement a multi-environment CI/CD promotion pipeline.
- Model Serving is defined separately and is **not** part of the committed job's DAG.
- The CSV is not included; provide it in the expected Unity Catalog volume.
- The feature set uses only height; the model should not be used for medical or personal health decisions.
- Adjust workspace URL, CLI profile, model version, compute, and permissions for your own environment.

## Official references

- [Databricks Asset Bundles](https://docs.databricks.com/dev-tools/bundles/index.html)
- [Databricks Unity Catalog](https://docs.databricks.com/data-governance/unity-catalog/index.html)
- [MLflow model tracking on Databricks](https://docs.databricks.com/mlflow/index.html)
- [Databricks Model Serving](https://docs.databricks.com/machine-learning/model-serving/index.html)

---

**Maintainer:** [Harsha260299](https://github.com/Harsha260299)  
**Project type:** Data Engineering + MLOps portfolio capstone
