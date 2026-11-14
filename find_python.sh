# Sourced by start.command / setup_draft.command / setup_mlx.command.
# Picks the app's Python: the first one that can import OmniVoice Core.
# Override with PODCAST_APP_PYTHON=/path/to/python3
pick_app_python() {
  local here; here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  local c
  for c in "$PODCAST_APP_PYTHON" "$here/../.venv/bin/python" \
           "/Library/Frameworks/Python.framework/Versions/Current/bin/python3" \
           "$(command -v python3 2>/dev/null)" "/opt/homebrew/bin/python3" "/usr/local/bin/python3"; do
    [ -n "$c" ] && [ -x "$c" ] || continue
    if PYTHONPATH="$here/..${PYTHONPATH:+:$PYTHONPATH}" "$c" -c "import omnivoice, fastapi" >/dev/null 2>&1; then echo "$c"; return 0; fi
  done
  return 1
}
