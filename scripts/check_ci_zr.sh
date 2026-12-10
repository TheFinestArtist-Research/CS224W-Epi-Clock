#!/usr/bin/env bash
# Run the repository's existing guard and Ubuntu/Python 3.11 CPU test selection.
# Usage: CI_PYTHON=/path/to/cpu/venv/bin/python bash scripts/check_ci_zr.sh [base] [head]
# Optional: CI_JUNIT_XML=/path/to/report.xml
set -euo pipefail

repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)
cd "$repo"
base=${1:-origin/zr}
head=${2:-HEAD}
python=${CI_PYTHON:-python}
if ! command -v rg >/dev/null 2>&1; then
    echo 'Install ripgrep as required by .github/workflows/tests.yml' >&2
    exit 2
fi
rg --version
git cat-file -e "$base^{commit}"
git cat-file -e "$head^{commit}"

export CUDA_VISIBLE_DEVICES=-1 MKL_CBWR=COMPATIBLE
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}

"$python" - <<'PY'
import sys
import torch
if sys.platform != 'linux' or sys.version_info[:2] != (3, 11):
    raise SystemExit('Use the Ubuntu/Python 3.11 environment from .github/workflows/tests.yml')
if torch.__version__.split('+')[0] != '2.14.1' or torch.version.cuda is not None:
    raise SystemExit('Use torch==2.14.1 from the official CPU wheel index')
print('CI interpreter:', sys.version.split()[0], 'torch:', torch.__version__, flush=True)
PY

guard=$(mktemp "${TMPDIR:-/tmp}/cs224w-ci-guard.XXXXXX")
empty_data=$(mktemp -d "${TMPDIR:-/tmp}/cs224w-ci-empty.XXXXXX")
cleanup() {
    rm -f -- "$guard"
    rmdir -- "$empty_data" 2>/dev/null || true
}
trap cleanup EXIT
export CS224W_DATA=$empty_data
if git cat-file -e "$base:.github/guards.sh" 2>/dev/null; then
    git show "$base:.github/guards.sh" > "$guard"
else
    cp .github/guards.sh "$guard"
fi
bash "$guard" "$base" "$head"
args=(-m pytest -m 'not thirdparty and not needs_data and not gpu' -q)
if [[ -n ${CI_JUNIT_XML:-} ]]; then
    args+=("--junitxml=$CI_JUNIT_XML")
fi
"$python" "${args[@]}"
