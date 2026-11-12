#!/usr/bin/env bash
# Run a Python module on Google Colab with colab_env.sh sourced.
set -euo pipefail

MODULE="${1:?usage: colab_job.sh <python.module> [args...]}"
shift

cd /content/lungscope
# shellcheck source=scripts/colab_env.sh
source scripts/colab_env.sh

python -m "$MODULE" "$@"
