#!/bin/bash

mkdir -p mlflow/mlruns

mlflow server \
  --backend-store-uri sqlite:///mlflow/mlflow.db \
  --default-artifact-root ./mlflow/mlruns \
  --host 0.0.0.0 \
  --port 5000
