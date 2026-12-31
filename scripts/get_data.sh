#!/bin/bash
set -e

# Determine the project root directory
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA_DIR="$PROJECT_ROOT/data/paper-tigers"

if [ ! -d "$DATA_DIR" ]; then
  echo "Cloning paper-tigers into $DATA_DIR..."
  mkdir -p "$PROJECT_ROOT/data"
  git clone https://github.com/Arth-Singh/paper-tigers "$DATA_DIR"
else
  echo "Folder $DATA_DIR already exists. Skipping clone."
fi

cd "$DATA_DIR"
git checkout a08a1e3b834407a622bc04673166cd2c21eaeed6

echo "Current commit hash: $(git rev-parse HEAD)"
