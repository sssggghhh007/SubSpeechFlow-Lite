#!/bin/sh
set -eu
dir=$(CDPATH='' cd -P -- "$(dirname -- "$0")" && pwd)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
if [ -n "${LITE_GPU_PYTHON:-}" ]; then
    exec "$LITE_GPU_PYTHON" -B -u -X utf8 "$dir/start.py" --gpu --external "$@"
fi
exec "$dir/python/bin/python3.12" -I -B -u -X utf8 "$dir/start.py" --gpu "$@"
