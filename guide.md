# Build and Commit Guide (personal laptop)

This rebuilds the project from scratch in the same order it was developed. Each step:
**create these files (paste from your email) → run and test → commit and open a PR → merge**.

**[ACCOUNT]** marks anything that needs a personal account login.

> The code was written on a locked-down work laptop where it could not be run, so each
> step below is also the first real test of that code. If something fails, fix it
> before committing that step.

---

## Files to email yourself

Email **these 23 files** (attachments are safest; if you paste text into the email body, send it as **plain text** so indentation and quotes don't get changed).

| # | File | Used in step |
|---|---|---|
| 1 | `.gitignore` | 1 |
| 2 | `.dockerignore` | 1 |
| 3 | `pytest.ini` | 1 |
| 4 | `requirements.txt` | 1 |
| 5 | `requirements-dev.txt` | 1 |
| 6 | `config.yaml` | 1 |
| 7 | `src/config.py` | 2 |
| 8 | `src/data/clean.py` | 2 |
| 9 | `src/data/upload.py` | 2 |
| 10 | `src/data/ingest.py` | 2 |
| 11 | `tests/test_clean.py` | 2 |
| 12 | `src/features.py` | 3–4 |
| 13 | `src/train.py` | 3–4 |
| 14 | `tests/test_features.py` | 3–4 |
| 15 | `src/api/main.py` | 5 |
| 16 | `tests/conftest.py` | 5 |
| 17 | `tests/test_api.py` | 5 |
| 18 | `Dockerfile` | 6 |
| 19 | `entrypoint.sh` | 6 |
| 20 | `scripts/deploy.sh` | 7 |
| 21 | `frontend/app.py` | 8 (**forward to your partner**) |
| 22 | `frontend/requirements.txt` | 8 (**forward to your partner**) |
| 23 | `README.md` | 9 (full version) |

Also email these **2 guide files** (for you, not committed):

- `local_guides/BUILD_AND_COMMIT_GUIDE.md` (this file)
- `local_guides/CODEX_README_PROMPT.md`

**Don't email** these. They're empty, and the guide creates them with `touch`:
`src/__init__.py`, `src/data/__init__.py`, `src/api/__init__.py`, `models/.gitkeep`

> Tip: put the file path in each email's subject (e.g. `src/data/clean.py`) so you can find the right one at each step.
> Check that your company allows emailing these files to a personal address before sending.

---

## Final folder structure

This is what `~/adult-income-mlops` will look like when you're done. Files marked `(empty)` are created with `touch`; everything else comes from your email.

```
adult-income-mlops/
├── .gitignore
├── .dockerignore
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
├── config.yaml
├── README.md
├── Dockerfile
├── entrypoint.sh
├── scripts/
│   └── deploy.sh
├── src/
│   ├── __init__.py            (empty)
│   ├── config.py
│   ├── features.py
│   ├── train.py
│   ├── data/
│   │   ├── __init__.py        (empty)
│   │   ├── clean.py
│   │   ├── upload.py
│   │   └── ingest.py
│   └── api/
│       ├── __init__.py        (empty)
│       └── main.py
├── tests/
│   ├── conftest.py
│   ├── test_clean.py
│   ├── test_features.py
│   └── test_api.py
├── frontend/                  (arrives through your partner's PR)
│   ├── app.py
│   └── requirements.txt
├── models/
│   └── .gitkeep               (empty)
└── docs/images/               (your screenshots, added in Step 9)
```

Generated when you run things (git-ignored, never commit): `.venv/`, `data/`, `mlruns/`, `artifacts/`, `models/model.joblib`, `models/metadata.json`.

**How to create a file from an email:** `mkdir -p` the folder (shown in each step), then open the file in an editor, paste the contents, and save. For example, with VS Code: `code src/config.py`. With nano: `nano src/config.py`, paste, then Ctrl+O, Enter, Ctrl+X.
Watch out for:
- Dotfiles (`.gitignore`, `.dockerignore`) must keep the leading dot.
- Saving with `.txt` added to the end (e.g. `Dockerfile.txt`). Check with `ls -a`.
- Lost indentation in `.py` and `.yaml` files, which will break them.

---

## Step 0: one-time setup

### 0a. Install tools

```bash
# Homebrew (skip if `brew --version` already works)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

brew install python@3.11 git gh
brew install --cask docker google-cloud-sdk visual-studio-code
```

Open **Docker Desktop** once and let it start. Then check:

```bash
python3.11 --version && git --version && gh --version && docker --version && gcloud --version
```

### 0b. Create the project folder

```bash
mkdir -p ~/adult-income-mlops
cd ~/adult-income-mlops
```

Every time you open a new terminal:

```bash
cd ~/adult-income-mlops
source .venv/bin/activate      # once it exists (Step 1)
```

### 0c. Log in to GitHub **[ACCOUNT: GitHub]**

```bash
gh auth login          # GitHub.com → HTTPS → login with browser
```

---

## Step 1: project scaffold (commit directly to `main`)

**Create from email:** `.gitignore`, `.dockerignore`, `pytest.ini`, `requirements.txt`, `requirements-dev.txt`, `config.yaml`

**Create empty files and a placeholder README** (the full README is added in Step 9):

```bash
mkdir -p models && touch models/.gitkeep
cat > README.md <<'EOF'
# Adult Income Prediction: A Reproducible ML Pipeline

End-to-end MLOps project: UCI Adult data on GCS → scikit-learn pipeline tracked with MLflow → FastAPI on Cloud Run → Streamlit front end.

_Work in progress._
EOF
ls -a          # check all 8 files are present with the right names
```

**Run**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt
```

**Commit** **[ACCOUNT: GitHub]**

```bash
git init -b main
git status                     # .venv must NOT be listed
git add .gitignore .dockerignore pytest.ini requirements.txt requirements-dev.txt config.yaml models/.gitkeep README.md
git commit -m "chore: project scaffold with config, dependencies, and ignore files"
gh repo create adult-income-mlops --public --source=. --remote=origin --push
```

On github.com: repo → **Settings → Collaborators → Add people** → invite your partner.

---

## Step 2: data cleaning and cloud storage → PR 1

```bash
git checkout main && git pull && git checkout -b feat/data-pipeline
mkdir -p src/data tests
touch src/__init__.py src/data/__init__.py
```

**Create from email:** `src/config.py`, `src/data/clean.py`, `src/data/upload.py`, `src/data/ingest.py`, `tests/test_clean.py`

**Run (local)**

```bash
pytest tests/test_clean.py         # 4 tests should pass
python -m src.data.clean           # expect ~45,000 rows, positive rate ~0.24
```

**Set up Google Cloud** **[ACCOUNT: Google Cloud]**

1. https://console.cloud.google.com → sign in with your **personal** Google account → start the free trial / set up billing (card required; this project should cost ~$0).
2. Create a project (e.g. `adult-income-mlops`) and note its **Project ID**.
3. In the terminal:

```bash
gcloud auth login                                  # for gcloud commands
gcloud config set project YOUR_PROJECT_ID
gcloud auth application-default login              # for the Python code
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
gcloud storage buckets create gs://YOUR_BUCKET_NAME --location=us-central1   # name must be globally unique
```

4. Edit `config.yaml`:

```yaml
data:
  source: gcs
gcs:
  bucket: YOUR_BUCKET_NAME
```

**Run (cloud)**

```bash
python -m src.data.upload          # -> gs://YOUR_BUCKET_NAME/adult/adult_clean.csv
python -m src.data.ingest          # downloads it back and prints the shape
```

**Commit → PR 1**

```bash
git status                         # data/ must NOT be listed
git add src/__init__.py src/config.py src/data/ tests/test_clean.py config.yaml
git commit -m "feat: download, clean, upload to GCS, and ingest UCI Adult data"
git push -u origin feat/data-pipeline
gh pr create --base main --title "Data pipeline: cleaning, GCS upload, and ingestion" --body "Adds data download/cleaning, GCS upload, and config-driven ingestion (local or GCS), with unit tests."
gh pr merge --merge --delete-branch     # or merge on github.com
git checkout main && git pull
```

---

## Steps 3–4: training pipeline and MLflow tracking → PR 2

```bash
git checkout -b feat/training
```

**Create from email:** `src/features.py`, `src/train.py`, `tests/test_features.py`

**Run**

```bash
pytest tests/test_features.py
python -m src.train                              # reads from GCS (data.source: gcs)
python -m src.train --model-type random_forest
python -m src.train                              # rerun the default so models/ holds the model you want to serve
mlflow ui --backend-store-uri mlruns             # http://127.0.0.1:5000
```

In MLflow, open experiment `adult-income`, compare the runs, and check `fairness/*` metrics and the `plots/` artifacts. Save screenshots to `docs/images/` (`mkdir -p docs/images`) for Step 9, but don't commit them yet. Press Ctrl+C to stop.

**Commit → PR 2**

```bash
git status                         # mlruns/, artifacts/, models/*.joblib must NOT be listed
git add src/features.py src/train.py tests/test_features.py
git commit -m "feat: config-driven training pipeline with MLflow tracking and fairness metrics"
git push -u origin feat/training
gh pr create --base main --title "Training pipeline with MLflow experiment tracking" --body "Stratified train/val/test split, logistic regression / random forest from config.yaml, MLflow logging of params, metrics, per-group fairness metrics, plots, and model."
gh pr merge --merge --delete-branch
git checkout main && git pull
```

---

## Step 5: FastAPI service → PR 3

```bash
git checkout -b feat/api
mkdir -p src/api
touch src/api/__init__.py
```

**Create from email:** `src/api/main.py`, `tests/conftest.py`, `tests/test_api.py`

**Run**

```bash
pytest                                       # all tests (clean, features, API)
uvicorn src.api.main:app --port 8080
```

In a second terminal (`cd ~/adult-income-mlops`):

```bash
curl http://localhost:8080/health
curl -X POST http://localhost:8080/predict -H "Content-Type: application/json" \
  -d '{"age": 42, "workclass": "Private", "education_num": 13, "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial", "relationship": "Husband", "capital_gain": 0, "capital_loss": 0, "hours_per_week": 45, "native_country": "United-States"}'
```

Also open http://localhost:8080/docs. Stop the server with Ctrl+C.

**Commit → PR 3**

```bash
git add src/api/ tests/conftest.py tests/test_api.py
git commit -m "feat: FastAPI service with /health, /metadata, and /predict"
git push -u origin feat/api
gh pr create --base main --title "FastAPI prediction service" --body "Loads the trained pipeline; /health, /metadata, /predict with input validation; tests use a model trained on synthetic data."
gh pr merge --merge --delete-branch
git checkout main && git pull
```

---

## Step 6: Docker → PR 4

```bash
git checkout -b feat/docker
```

**Create from email:** `Dockerfile` (no extension), `entrypoint.sh`

```bash
chmod +x entrypoint.sh
```

**Run** (Docker Desktop must be running)

```bash
docker build -t adult-income .

# full pipeline in a container; mounts your Google credentials read-only because data.source is gcs
docker run --rm \
  -v "$HOME/.config/gcloud:/home/appuser/.config/gcloud:ro" \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models:/app/models" \
  -v "$(pwd)/mlruns:/app/mlruns" \
  adult-income pipeline

docker build -t adult-income .            # rebuild so the trained model is baked in
docker run --rm -p 8080:8080 adult-income
```

In a second terminal: `curl http://localhost:8080/health`. Stop with Ctrl+C.

**Commit → PR 4**

```bash
git add Dockerfile entrypoint.sh
git commit -m "feat: Docker image with clean/train/pipeline/serve entry points"
git push -u origin feat/docker
gh pr create --base main --title "Containerize training and serving" --body "Single python:3.11-slim image; entrypoint supports serve (default), clean, train, pipeline."
gh pr merge --merge --delete-branch
git checkout main && git pull
```

---

## Step 7: deploy the API to Cloud Run → PR 5 **[ACCOUNT: Google Cloud]**

```bash
git checkout -b feat/cloud-run-deploy
mkdir -p scripts
```

**Create from email:** `scripts/deploy.sh`

```bash
chmod +x scripts/deploy.sh
```

**Run** (Docker Desktop running, `models/` holds the model to serve)

```bash
PROJECT_ID=YOUR_PROJECT_ID ./scripts/deploy.sh
```

- The first run takes a few minutes.
- If asked "Allow unauthenticated invocations?", answer **y**.
- It prints `==> Deployed: https://adult-income-api-xxxxx.run.app`. **Save this URL.**

```bash
URL=https://adult-income-api-xxxxx.run.app
curl $URL/health
curl -X POST $URL/predict -H "Content-Type: application/json" \
  -d '{"age": 42, "workclass": "Private", "education_num": 13, "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial", "relationship": "Husband", "capital_gain": 0, "capital_loss": 0, "hours_per_week": 45, "native_country": "United-States"}'
```

**Commit → PR 5**

```bash
git add scripts/deploy.sh
git commit -m "feat: script to build, push, and deploy the API to Cloud Run"
git push -u origin feat/cloud-run-deploy
gh pr create --base main --title "Cloud Run deployment script" --body "Builds a linux/amd64 image, pushes to Artifact Registry, deploys a public Cloud Run service, and checks /health."
gh pr merge --merge --delete-branch
git checkout main && git pull
```

---

## Step 8: Streamlit front end → PR 6 (**your PARTNER authors this PR**)

### 8a. Forward the files to your partner

Forward the emails for `frontend/app.py` and `frontend/requirements.txt`.

### 8b. Partner, on their laptop **[ACCOUNT: partner's GitHub]**

```bash
git clone https://github.com/YOUR_USERNAME/adult-income-mlops.git
cd adult-income-mlops
git checkout -b feat/frontend
mkdir -p frontend
# create frontend/app.py and frontend/requirements.txt from the email
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r frontend/requirements.txt
API_URL=https://adult-income-api-xxxxx.run.app streamlit run frontend/app.py   # test at http://localhost:8501
git add frontend/app.py frontend/requirements.txt
git commit -m "feat: Streamlit front end that calls the deployed prediction API"
git push -u origin feat/frontend
gh pr create --base main --title "Streamlit front end" --body "Form built from /metadata, calls /predict on the deployed API, shows label and probability."
```

### 8c. You: review, merge, pull, and test

On github.com, review the PR, **Approve**, then **Merge**. Then:

```bash
git checkout main && git pull
pip install -r frontend/requirements.txt
API_URL=https://adult-income-api-xxxxx.run.app streamlit run frontend/app.py
```

Open http://localhost:8501, submit the form, and screenshot it into `docs/images/`.

> **Don't** create the `frontend/` files yourself before pulling. If you do, `git pull` will refuse to overwrite them.

### 8d. Deploy on Streamlit Community Cloud **[ACCOUNT: GitHub via Streamlit]**

1. https://share.streamlit.io → **sign in with GitHub** → authorize access to the repo.
2. **Create app** → **Deploy a public app from GitHub**.
3. Repository `YOUR_USERNAME/adult-income-mlops`, branch `main`, main file path `frontend/app.py`.
4. **Advanced settings** → Python **3.11** → **Secrets**:
   ```toml
   API_URL = "https://adult-income-api-xxxxx.run.app"
   ```
5. **Deploy**. Submit the form to confirm it works, then open it in an incognito window to confirm it's public. **Save the app URL.**

---

## Step 9: documentation → PR 7

```bash
git checkout -b docs/readme
```

**Create from email:** `README.md`. Replace the entire placeholder content with the full README.

**Fill in** the live URLs, team names, `YOUR_ORG/YOUR_REPO`, and the results and fairness tables from MLflow. Either:
- paste the prompt from `CODEX_README_PROMPT.md` (from your email) into Codex, run from `~/adult-income-mlops`, or
- edit by hand: `mlflow ui --backend-store-uri mlruns` and copy the metrics.

Then rewrite the **Ethics and Limitations** section in your own words.

**Commit → PR 7**

```bash
git status                         # only README.md and docs/images/ should be listed
git add README.md docs/images/
git commit -m "docs: README with setup, usage, deployment, results, and ethics"
git push -u origin docs/readme
gh pr create --base main --title "Project documentation" --body "Full README: overview, dataset, model and evaluation, cloud services, setup/usage, deployment, live links, ethics."
```

Ask your partner to review and approve, then merge:

```bash
gh pr merge --merge --delete-branch
git checkout main && git pull
```

---

## Final checks

```bash
git log --oneline --graph          # scaffold + 7 merged PRs
gh pr list --state merged          # PR "Streamlit front end" authored by your partner
git ls-files                       # should match the folder structure above; no data/, mlruns/, models/*.joblib, secrets
```

Deliverables checklist:
- [ ] Public GitHub repo with all code, `config.yaml`, `requirements.txt`, `Dockerfile`
- [ ] README: overview, dataset + link, model + evaluation, cloud services, setup/usage, deploy docs, **live links**
- [ ] MLflow runs logged (screenshots in README)
- [ ] Branches and PRs; **partner authored the front-end PR**
- [ ] Cloud Run `/predict` is publicly reachable (curl it from another device)
- [ ] Streamlit app is public, linked in the README, and calls the live API
- [ ] Ethics and limitations written in your own words

After grading, to stop any billing, see "Cost and cleanup" in the README.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `IndentationError` / `SyntaxError` in a `.py` file | Indentation or quotes got mangled in the email; re-paste from the attachment or plain-text version |
| YAML error loading `config.yaml` | Same as above: indentation must be spaces, exactly as in the original |
| File not found but you created it | Check for a hidden `.txt` extension: `ls -a` |
| `pip install` fails building a package | Make sure the venv uses Python **3.11** (`python --version` inside the venv) |
| `ModuleNotFoundError: src` | Run from `~/adult-income-mlops`, and check that `src/__init__.py` (and `src/data/`, `src/api/` ones) exist |
| API: `FileNotFoundError: models/model.joblib` | Run `python -m src.train` first |
| `DefaultCredentialsError` on upload/ingest/train | `gcloud auth application-default login` |
| Docker pipeline: GCS permission/credential error | Check the `$HOME/.config/gcloud` mount in the `docker run` command |
| `./entrypoint.sh: permission denied` in Docker | `chmod +x entrypoint.sh`, then rebuild |
| Cloud Run: `exec format error` | Build with `--platform linux/amd64` (deploy.sh does this) |
| Cloud Run returns 403 | Redeploy with `--allow-unauthenticated` (deploy.sh does this) |
| Streamlit: "Could not reach the model API" | Check the `API_URL` secret (base URL only, no trailing path); the first request after idle can take ~10s |
| `Cannot connect to the Docker daemon` | Start Docker Desktop |
| `git pull` says untracked frontend files would be overwritten | Delete your local `frontend/` folder and pull again |
