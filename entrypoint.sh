#!/bin/sh
set -e

case "$1" in
  serve)
    exec uvicorn src.api.main:app --host 0.0.0.0 --port "${PORT:-8080}"
    ;;
  clean)
    shift
    exec python -m src.data.clean "$@"
    ;;
  train)
    shift
    exec python -m src.train "$@"
    ;;
  pipeline)
    shift
    python -m src.data.clean
    exec python -m src.train "$@"
    ;;
  *)
    exec "$@"
    ;;
esac
