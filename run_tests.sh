#!/usr/bin/env bash
# Run podcast_app's tests and lint. Needs no model download, GPU or credentials.
#   ./podcast_app/run_tests.sh            (from ~/OmniVoice, venv active)
# First time:  pip install -r podcast_app/requirements-dev.txt
set -euo pipefail
cd "$(dirname "$0")"
export PODCAST_TTS_MOCK=1
python -m pytest -q -p no:cacheprovider tests "$@"
if command -v ruff >/dev/null 2>&1; then
  ruff check server tests
fi
