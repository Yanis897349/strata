#!/bin/sh
# Run the generated suite without an experiment directory or installed model.
set -eu
umask 077
usage() {
    echo "Usage: sh training/check.sh [cpu|mps|cuda]" >&2
    exit 2
}
[ "$#" -le 1 ] || usage
device=${1-cpu}
case "$device" in
    cpu) set -- --torch-backend cpu ;;
    mps) set -- ;; # The native macOS wheel includes Metal.
    cuda) set -- --torch-backend cu132 ;;
    *) usage ;;
esac
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

python_version=3.14.7
uv venv --python "$python_version" "$work/tools"
uv pip install --python "$work/tools" --only-binary :all: mypy==2.5.0 ruff==0.17.8
"$work/tools/bin/ruff" check --no-cache training
"$work/tools/bin/ruff" format --no-cache --check training

uv venv --python "$python_version" "$work/env"
uv pip install --python "$work/env" --only-binary :all: "$@" \
    -r training/requirements.txt -r training/view/requirements.txt -r training/view2/requirements.txt
uv pip check --python "$work/env"
"$work/tools/bin/mypy" --config-file training/pyproject.toml \
    --python-executable "$work/env/bin/python" --cache-dir "$work/mypy" training
STRATA_TEST_DEVICE="$device" "$work/env/bin/python" -IB -m unittest discover -s training
