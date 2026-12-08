#!/usr/bin/env bash
# Validate EEE records (the CLI dispatches on the file name: <uuid>.json -> aggregate,
# _items.jsonl / _samples.jsonl -> instance, _traces.jsonl -> traces, optionally compressed).
# Usage: scripts/validate.sh <file-or-dir> [<file-or-dir> ...]
set -euo pipefail
[ "$#" -ge 1 ] || { echo "usage: validate.sh <file-or-dir> [...]" >&2; exit 2; }
files=()
for p in "$@"; do
  if [ -d "$p" ]; then
    while IFS= read -r -d '' f; do files+=("$f"); done \
      < <(find "$p" -type f \( \
        -name '*.json' -o -name '*.jsonl' \
        -o -name '*.json.zst' -o -name '*.jsonl.zst' \
        -o -name '*.json.gz' -o -name '*.jsonl.gz' \
        -o -name '*.json.bz2' -o -name '*.jsonl.bz2' \
        -o -name '*.json.xz' -o -name '*.jsonl.xz' \
        -o -name '*.json.lz4' -o -name '*.jsonl.lz4' \
      \) -print0)
  else
    files+=("$p")
  fi
done
[ "${#files[@]}" -ge 1 ] || { echo "no EEE .json/.jsonl files under: $*" >&2; exit 2; }
# Validate the files at their canonical data/<collection>/<dev>/<model>/ and
# flat/objects/<aa>/<bb>/ paths so the CLI's semantic checks run.
uv run python -m every_eval_ever validate "${files[@]}"
