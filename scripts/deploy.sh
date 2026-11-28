#!/usr/bin/env bash
# Build the API image, push it to Artifact Registry, and deploy it to Cloud Run.
# Usage: PROJECT_ID=my-project ./scripts/deploy.sh   (optional: REGION, REPO, SERVICE, TAG)
set -euo pipefail

: "${PROJECT_ID:?Set PROJECT_ID to your Google Cloud project ID}"
REGION="${REGION:-us-central1}"
REPO="${REPO:-mlops}"
SERVICE="${SERVICE:-adult-income-api}"
TAG="${TAG:-$(date +%Y%m%d-%H%M%S)}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:${TAG}"

cd "$(dirname "$0")/.."

if [[ ! -f models/model.joblib || ! -f models/metadata.json ]]; then
  echo "models/model.joblib or models/metadata.json not found. Run 'python -m src.train' first." >&2
  exit 1
fi

echo "==> Project ${PROJECT_ID}, region ${REGION}"
gcloud config set project "${PROJECT_ID}"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com

if ! gcloud artifacts repositories describe "${REPO}" --location="${REGION}" >/dev/null 2>&1; then
  echo "==> Creating Artifact Registry repository ${REPO}"
  gcloud artifacts repositories create "${REPO}" --repository-format=docker --location="${REGION}"
fi
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet

echo "==> Building ${IMAGE}"
# Cloud Run runs linux/amd64; required when building on Apple Silicon.
docker build --platform linux/amd64 -t "${IMAGE}" .
docker push "${IMAGE}"

echo "==> Deploying ${SERVICE}"
gcloud run deploy "${SERVICE}" \
  --image "${IMAGE}" \
  --region "${REGION}" \
  --allow-unauthenticated \
  --memory 1Gi \
  --port 8080

URL="$(gcloud run services describe "${SERVICE}" --region "${REGION}" --format='value(status.url)')"
echo "==> Deployed: ${URL}"
curl -fsS "${URL}/health" && echo
