---
trigger: always_on
description: Never run inline Python via python -c or heredoc (python - << 'EOF'); always write script files to the artifacts/scratch directory or /tmp.
---

## No Inline Python Execution

- **NEVER** run Python code inline via `python -c ...`, `python3 -c ...`, `.venv/bin/python -c ...`, `uv run python -c ...`, or heredoc (`python - << 'EOF'`, `.venv/bin/python - << 'EOF'`, etc.).
- **ALWAYS** write ad-hoc or temporary Python code into a `.py` file inside the conversation's artifact/scratch directory (`<appDataDir>/brain/<conversation-id>/scratch/`) or `/tmp/` first, then execute that script file (e.g., `.venv/bin/python /tmp/check.py`).
