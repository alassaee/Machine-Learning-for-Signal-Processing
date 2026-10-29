#!/bin/bash
set -eo pipefail
module load StdEnv/2023 python/3.11
virtualenv --no-download .venv
source .venv/bin/activate
pip install --no-index --upgrade pip
pip install -r requirements.txt
mkdir -p logs
