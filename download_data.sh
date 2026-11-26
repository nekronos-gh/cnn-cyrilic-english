#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"

# Output directories
DATA_DIR="$ROOT/data"
CMNIST_DIR="$DATA_DIR/cmnist"
TFDS_DATA_DIR="$DATA_DIR/tensorflow_datasets"

mkdir -p "$DATA_DIR"

# Download CMNIST binary images
echo "Downloading CMNIST ..."

if [[ ! -d "$CMNIST_DIR/.git" ]]; then
	git clone --filter=blob:none --sparse --depth 1 \
		https://github.com/bolattleubayev/cmnist.git \
		"$CMNIST_DIR"
fi

git -C "$CMNIST_DIR" sparse-checkout set allbi

# Download EMNIST using TensorFlow Datasets
echo "Downloading EMNIST ..."

TFDS_DATA_DIR="$TFDS_DATA_DIR" "$PYTHON" - <<'PY'
import os
import tensorflow_datasets as tfds

builder = tfds.builder(
    "emnist/letters",
    data_dir=os.environ["TFDS_DATA_DIR"],
)

builder.download_and_prepare()
PY

echo "Dataset download complete!"
