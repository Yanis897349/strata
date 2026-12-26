#!/bin/sh
# Run the generated suite without an experiment directory or installed model.
set -eu
umask 077
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

python_version=3.14.7
uv venv --python "$python_version" "$work/tools"
uv pip install --python "$work/tools" --only-binary :all: mypy==2.5.0 ruff==0.17.8
"$work/tools/bin/ruff" check --no-cache training
"$work/tools/bin/ruff" format --no-cache --check training

uv venv --python "$python_version" "$work/env"
uv pip install --python "$work/env" --only-binary :all: --torch-backend cpu \
    -r training/requirements.txt -r training/view/requirements.txt
uv pip check --python "$work/env"
"$work/tools/bin/mypy" --config-file training/pyproject.toml \
    --python-executable "$work/env/bin/python" --cache-dir "$work/mypy" training
"$work/env/bin/python" -IB -m unittest discover -s training
