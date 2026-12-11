#!/usr/bin/env bash
set -euo pipefail
: "${CCL_DATA_ROOT:?Set CCL_DATA_ROOT to dataset/feature root}"
: "${CCL_OUTPUT_ROOT:?Set CCL_OUTPUT_ROOT to output directory}"
mkdir -p "$CCL_OUTPUT_ROOT"
PYTHONPATH="$(cd "$(dirname "$0")/../src" && pwd)" python3 -m ccl_vpr.train_student "$@"
