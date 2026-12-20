#!/usr/bin/env bash
# Run from any directory with the arguments accepted by training/run_sft.py.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python}" "$script_dir/run_sft.py" "$@"
