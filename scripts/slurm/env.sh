module load StdEnv/2023 python/3.11
source .venv/bin/activate
if [ -f .env ]; then
    set -a
    source .env
    set +a
fi
