# Adult Income Prediction: A Reproducible ML Pipeline

From data to decisions: an end-to-end MLOps project that ingests census data from the cloud, trains and tracks a classifier, serves it as an API on Google Cloud Run, and exposes it through a Streamlit front end.

- **Live front end:** [https://adult-income-predictor-aipi510.streamlit.app/](https://adult-income-predictor-aipi510.streamlit.app/)
- **Live API:** [https://adult-income-api-3jms2hmnaa-uc.a.run.app/](https://adult-income-api-3jms2hmnaa-uc.a.run.app/) (interactive docs at `/docs`)

**Quick start**

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m src.data.clean            # download + clean data
python -m src.train                 # train + log to MLflow
pytest                              # run tests
uvicorn src.api.main:app --port 8080
streamlit run frontend/app.py       # in a second terminal (after: pip install -r frontend/requirements.txt)
```

## Project Overview and Goals

- Host a cleaned public dataset in cloud storage and ingest it programmatically.
- Build a modular, config-driven training pipeline (`config.yaml`).
- Track experiments (parameters, metrics, plots, models) with MLflow.
- Containerize training and serving with Docker.
- Serve predictions through a FastAPI `/predict` endpoint deployed to Google Cloud Run.
- Provide an interactive front end that calls the live API.
- Reflect on the ethical implications and limitations of the model.

## Problem Definition

| | |
|---|---|
| **Dataset** | [UCI Adult (Census Income)](https://archive.ics.uci.edu/dataset/2/adult), extracted from the 1994 US Census (~48.8k rows, 14 attributes), CC BY 4.0 |
| **Task** | Binary classification |
| **Target** | `income`: `1` if annual income > $50K, else `0` (~24% positive, imbalanced) |
| **Primary metric** | F1 score (positive class), because classes are imbalanced |
| **Secondary metrics** | ROC-AUC, accuracy, precision, recall |

**Model features**

- Numeric: `age`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`
- Categorical: `workclass`, `marital_status`, `occupation`, `relationship`, `native_country`

**Excluded columns**

- `fnlwgt`: a census sampling weight, not a property of the person.
- `education`: duplicates `education_num`.
- `sex`, `race`: sensitive attributes. They are **not** used as model inputs, but are kept in the data to audit prediction rates and recall per group (see [Ethics and Limitations](#ethics-and-limitations)).

## Project Structure

```
├── config.yaml                 # all pipeline settings: data source, features, split, model, MLflow, paths
├── requirements.txt            # pipeline + API dependencies (used by the Docker image)
├── requirements-dev.txt        # + pytest, httpx
├── Dockerfile                  # one image for clean / train / pipeline / serve
├── entrypoint.sh               # container command dispatcher
├── pytest.ini
├── scripts/
│   └── deploy.sh               # build, push, and deploy the API to Cloud Run
├── src/
│   ├── config.py               # load_config()
│   ├── data/
│   │   ├── clean.py            # download raw UCI files -> cleaned CSV
│   │   ├── upload.py           # cleaned CSV -> Google Cloud Storage
│   │   └── ingest.py           # load data from GCS or local disk
│   ├── features.py             # preprocessing (scaling + one-hot encoding)
│   ├── train.py                # split, train, evaluate, MLflow logging, save model
│   └── api/
│       └── main.py             # FastAPI app: /health, /metadata, /predict
├── frontend/
│   ├── app.py                  # Streamlit UI calling the deployed API
│   └── requirements.txt
├── tests/                      # unit tests for cleaning, features, and the API
└── models/                     # model.joblib + metadata.json written by training (git-ignored)
```

Generated and git-ignored: `data/`, `mlruns/`, `artifacts/`, `models/*`.

## Cloud Services Used

| Service | Purpose |
|---|---|
| **Google Cloud Storage** | Hosts the cleaned dataset (`gs://BUCKET/adult/adult_clean.csv`); read by the pipeline when `data.source: gcs` |
| **Google Artifact Registry** | Stores the API Docker image |
| **Google Cloud Run** | Runs the containerized FastAPI service with a public HTTPS endpoint |
| **Streamlit Community Cloud** | Hosts the public front end |
| **MLflow** (local file store, `mlruns/`) | Experiment tracking; can point at a remote server via `MLFLOW_TRACKING_URI` |

## Setup

Requirements: Python 3.11, Docker, and (for the cloud steps) the [gcloud CLI](https://cloud.google.com/sdk/docs/install).

```bash
git clone https://github.com/ishan-madan/aipi510_mod3_project.git
cd aipi510_mod3_project
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Usage

### Prepare the data

```bash
python -m src.data.clean        # downloads raw UCI files -> data/processed/adult_clean.csv
pytest tests/test_clean.py      # unit tests for parsing/cleaning
```

Cleaning steps: parse `?` as missing, strip the trailing `.` from labels in `adult.test`, map `income` to 0/1, drop `fnlwgt` and `education`, then drop rows with missing values and duplicates. Train and test files are combined; the pipeline makes its own split.

### Host the data on Google Cloud Storage

Requires a Google Cloud project with billing enabled and the [gcloud CLI](https://cloud.google.com/sdk/docs/install).

```bash
gcloud auth login
gcloud auth application-default login          # lets the Python client access GCS
gcloud config set project aipi-mod3-project
gcloud storage buckets create gs://aipi-mod3-project-bucket --location=us-central1
```

Set `gcs.bucket` in `config.yaml` to your bucket name, then:

```bash
python -m src.data.upload       # data/processed/adult_clean.csv -> gs://BUCKET/adult/adult_clean.csv
```

To make the pipeline read from the cloud, set `data.source: gcs` in `config.yaml`. Check ingestion with:

```bash
python -m src.data.ingest       # downloads to data/downloaded/ and prints the shape
```

### Train the model

All settings (data source, features, split ratios, model type, hyperparameters, seed) come from `config.yaml`.

```bash
python -m src.train                                 # uses model.type from config.yaml
python -m src.train --model-type random_forest      # compare another model without editing config
pytest                                              # all unit tests
```

Pipeline: load data (`src/data/ingest.py`) → stratified 70/15/15 train/val/test split → scikit-learn `Pipeline` (`StandardScaler` on numeric columns + `OneHotEncoder` on categorical columns, then the classifier) → evaluation on validation and test sets → logging to MLflow.

Outputs:
- `models/model.joblib`: the fitted pipeline (preprocessing + model), loaded by the API
- `models/metadata.json`: feature ranges and categorical options from the training data, plus test metrics (served by the API to build the front-end form)
- `artifacts/`: confusion matrix and ROC curve plots

### View experiments (MLflow)

Each training run logs to MLflow:
- **Parameters:** model type and hyperparameters, seed, split sizes, row counts, feature list, data source
- **Metrics:** `val_*` and `test_*` accuracy, precision, recall, F1, ROC-AUC; `fairness/<group>/selection_rate` and `fairness/<group>/recall` per `sex` and `race` value on the test set
- **Artifacts:** confusion matrix and ROC plots, `metadata.json`, and the MLflow-format model with an input example

```bash
mlflow ui --backend-store-uri mlruns    # open http://127.0.0.1:5000
```

Runs are stored locally in `mlruns/`. To log to a remote MLflow server instead, set `MLFLOW_TRACKING_URI`.

### Build and test the API locally

The API (`src/api/main.py`, FastAPI) loads `models/model.joblib` and `models/metadata.json` at startup (override with `MODEL_PATH` / `METADATA_PATH`), so train first.

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Status and loaded model type |
| `/metadata` | GET | Valid categorical options and numeric ranges for each feature, plus test metrics |
| `/predict` | POST | JSON features → prediction, label, and probability |
| `/docs` | GET | Interactive Swagger UI |

```bash
uvicorn src.api.main:app --reload --port 8080
```

```bash
curl http://localhost:8080/health

curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 42, "workclass": "Private", "education_num": 13,
       "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial",
       "relationship": "Husband", "capital_gain": 0, "capital_loss": 0,
       "hours_per_week": 45, "native_country": "United-States"}'
# -> {"prediction": 1, "label": ">50K", "probability": 0.xx}
```

Invalid input (wrong type, out of range, missing field, or a category not seen in training) returns `422` with details.

API tests run against a small model trained on synthetic data, so they don't need the real dataset:

```bash
pytest tests/test_api.py
```

### Run with Docker

One image covers every stage. `entrypoint.sh` commands:

| Command | What it runs |
|---|---|
| `serve` (default) | `uvicorn` API on `$PORT` (default 8080) |
| `clean` | `python -m src.data.clean` |
| `train [--model-type ...]` | `python -m src.train` |
| `pipeline [--model-type ...]` | clean, then train |
| anything else | run as a normal command (e.g. `pytest`, `mlflow ui ...`) |

**1. Build the image**

```bash
docker build -t adult-income .
```

**2. Run the full pipeline in a container.** Mount `data/`, `models/`, and `mlruns/` so the outputs persist on your machine:

```bash
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models:/app/models" \
  -v "$(pwd)/mlruns:/app/mlruns" \
  adult-income pipeline
```

With `data.source: gcs`, also mount your Google application-default credentials read-only so the container can read the bucket:

```bash
docker run --rm \
  -v "$HOME/.config/gcloud:/home/appuser/.config/gcloud:ro" \
  -v "$(pwd)/models:/app/models" -v "$(pwd)/mlruns:/app/mlruns" \
  adult-income train
```

**3. View the container's MLflow runs.** Artifact paths are recorded as `/app/mlruns/...`, so serve the UI from the container:

```bash
docker run --rm -p 5000:5000 -v "$(pwd)/mlruns:/app/mlruns" \
  adult-income mlflow ui --host 0.0.0.0 --backend-store-uri /app/mlruns
```

**4. Serve the API.** The serving image bakes in `models/`, so **rebuild after training**:

```bash
docker build -t adult-income .
docker run --rm -p 8080:8080 adult-income
curl http://localhost:8080/health
```

### Deploy to the cloud

The API is deployed to **Google Cloud Run** from the Docker image, which is stored in **Artifact Registry**. Prerequisites: a Google Cloud project with billing enabled, the gcloud CLI, Docker, and a trained model in `models/`.

```bash
gcloud auth login
```

**Option A: deploy script**

```bash
PROJECT_ID=your-project-id ./scripts/deploy.sh
# optional overrides: REGION (us-central1), REPO (mlops), SERVICE (adult-income-api), TAG (timestamp)
```

The script enables the required APIs, creates the Artifact Registry repo if it doesn't exist, builds and pushes the image, deploys to Cloud Run, and calls `/health` on the new URL.

**Option B: manual commands**

```bash
PROJECT_ID=your-project-id
REGION=us-central1
IMAGE=$REGION-docker.pkg.dev/$PROJECT_ID/mlops/adult-income-api:v1

gcloud config set project $PROJECT_ID
gcloud services enable run.googleapis.com artifactregistry.googleapis.com
gcloud artifacts repositories create mlops --repository-format=docker --location=$REGION
gcloud auth configure-docker $REGION-docker.pkg.dev

docker build --platform linux/amd64 -t $IMAGE .    # --platform needed on Apple Silicon
docker push $IMAGE

gcloud run deploy adult-income-api \
  --image $IMAGE --region $REGION \
  --allow-unauthenticated --memory 1Gi --port 8080
```

`--allow-unauthenticated` makes the endpoint publicly reachable, which the front end needs.

**Test the live endpoint**

```bash
URL=$(gcloud run services describe adult-income-api --region us-central1 --format='value(status.url)')
curl $URL/health
curl -X POST $URL/predict -H "Content-Type: application/json" \
  -d '{"age": 42, "workclass": "Private", "education_num": 13,
       "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial",
       "relationship": "Husband", "capital_gain": 0, "capital_loss": 0,
       "hours_per_week": 45, "native_country": "United-States"}'
```

**Cost and cleanup.** Cloud Run scales to zero when idle and has a free monthly tier, so a class project should cost little or nothing. To remove everything afterwards:

```bash
gcloud run services delete adult-income-api --region us-central1
gcloud artifacts repositories delete mlops --location us-central1
gcloud storage rm -r gs://aipi-mod3-project-bucket
```

### Front end (Streamlit)

`frontend/app.py` calls `GET /metadata` to build the input form (dropdowns and sliders filled with values from the training data), sends `POST /predict`, and shows the predicted label and probability. It has its own minimal `frontend/requirements.txt`.

The API address is read from the `API_URL` environment variable, then the Streamlit secret `API_URL`, and otherwise defaults to `http://localhost:8080`.

**Run locally** (with the API running on port 8080):

```bash
pip install -r frontend/requirements.txt
streamlit run frontend/app.py
# or against the deployed API:
API_URL=https://adult-income-api-3jms2hmnaa-uc.a.run.app streamlit run frontend/app.py
```

**Deploy to Streamlit Community Cloud** (free):

1. Push the repo to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app**.
3. Select the repo, branch `main`, and main file path `frontend/app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   API_URL = "https://adult-income-api-3jms2hmnaa-uc.a.run.app"
   ```
5. Deploy, then put the app URL at the top of this README.

## Model Architecture and Evaluation

```
raw features ─┬─ numeric (5)     ─> StandardScaler ──┐
              └─ categorical (5) ─> OneHotEncoder ───┴─> classifier ─> P(income > $50K)
```

The preprocessing and classifier are one scikit-learn `Pipeline`, saved as a single file, so the API applies exactly the same transformations used in training. `OneHotEncoder(handle_unknown="ignore")` makes unseen categories safe, and the API additionally rejects categories not seen in training.

| Model | Config key | Hyperparameters (in `config.yaml`) |
|---|---|---|
| Random forest (default) | `random_forest` | `n_estimators=200`, `max_depth=12`, `min_samples_leaf=5` |
| Logistic regression | `logistic_regression` | `C=1.0`, `max_iter=1000` |

**Evaluation protocol:** stratified 70/15/15 train/validation/test split with `seed: 42`. Validation metrics are used to compare runs; test metrics are reported once per run. The decision threshold is 0.5.

**Results** (most recent successful MLflow run for each model type):

| Model | Val F1 | Test F1 | Test ROC-AUC | Test accuracy | Test precision | Test recall |
|---|---|---|---|---|---|---|
| Logistic regression | 0.660 | 0.650 | 0.896 | 0.837 | 0.715 | 0.596 |
| Random forest | 0.661 | 0.665 | 0.908 | 0.856 | 0.813 | 0.562 |

**Fairness audit (test set, random forest):**

| Group | Selection rate (predicted >50K) | Recall |
|---|---|---|
| sex = Female | 0.079 | 0.509 |
| sex = Male | 0.225 | 0.574 |
| race = White | 0.187 | 0.563 |
| race = Black | 0.081 | 0.521 |
| race = Asian-Pac-Islander | 0.230 | 0.654 |
| race = Amer-Indian-Eskimo | 0.065 | 0.500 |
| race = Other | 0.028 | 0.000 |

Random forest was selected; its validation F1 (0.661) was slightly higher than logistic regression's (0.660), and `models/metadata.json` identifies the saved model as random forest. Across the audited sex and race groups, the largest selection-rate gap is 0.197 (Male 0.225 vs. Other 0.028), and the largest recall gap is 0.654 (Asian-Pac-Islander 0.654 vs. Other 0.000).

### Screenshots

![MLflow experiment runs](docs/images/mlflow_runs.png)

## Ethics and Limitations

- **Historical bias.** The data comes from the 1994 US Census and reflects the pay gaps of that time by sex, race, and national origin. A model trained on it learns and reproduces those patterns.
- **Sensitive attributes and proxies.** `sex` and `race` are excluded from the model inputs, but that does not make the model fair. Other features act as proxies: `relationship` (`Husband` / `Wife`) almost directly encodes sex, and `native_country` and `marital_status` correlate with protected characteristics. We therefore log per-group selection rate and recall to MLflow (`fairness/*` metrics) to measure disparities instead of assuming they are gone.
- **Outdated and narrow data.** Incomes are 1994 dollars and not inflation-adjusted ($50K in 1994 is roughly $105K today), the sample is US-only, and the label is a coarse yes/no threshold.
- **Class imbalance.** Only ~24% of rows are >$50K, so accuracy alone is misleading; we report F1, precision, recall, and ROC-AUC.
- **Missing data handling.** Rows with missing `workclass`, `occupation`, or `native_country` (~7%) are dropped, which may under-represent some groups.
- **Intended use.** This is an educational MLOps demo. It must **not** be used for decisions about real people (lending, hiring, housing, benefits). The front end shows this disclaimer.
- **Model limitations.** Simple linear and tree models, a fixed 0.5 threshold, and no calibration analysis or hyperparameter search.
