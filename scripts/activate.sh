#!/usr/bin/env bash
# Source from any working directory. The Python prefix stays inside CS431/env.
SGC_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -x "$SGC_PROJECT_ROOT/env/bin/python" ]]; then
    printf '%s\n' 'Missing env/bin/python; run bash scripts/setup.sh first.' >&2
    return 1
fi
if [[ "${VIRTUAL_ENV:-}" != "$SGC_PROJECT_ROOT/env" ]]; then
    export PATH="$SGC_PROJECT_ROOT/env/bin:$PATH"
fi
export VIRTUAL_ENV="$SGC_PROJECT_ROOT/env"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$SGC_PROJECT_ROOT/src:$SGC_PROJECT_ROOT/third_party/rf-detr/src${PYTHONPATH:+:$PYTHONPATH}"
export RF_HOME="$SGC_PROJECT_ROOT/.cache/weights"
export HF_HOME="$SGC_PROJECT_ROOT/.cache/huggingface"
# Unix-domain sockets need short paths; persistent caches stay in the project.
export TMPDIR="/tmp"
export PIP_CACHE_DIR="$SGC_PROJECT_ROOT/env/cache/pip"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
