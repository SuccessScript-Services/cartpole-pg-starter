#!/bin/bash
# Build ~/Documents/Deliverables.zip after the recording, in one command:
#     bash scripts/make_deliverables.sh
#
# Deliverables/
#   input 1/             the repo exactly as committed (git HEAD), before your edits
#   final output 1/      the repo as it is now on disk (your edits), without .git/.idea/.venv
#   final output 2.csv   the CSV written by pg_agent.report during the recording
#
# Optional first argument: the project folder (default: this repo).
set -euo pipefail

PROJECT="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
CSV_NAME="final output 2.csv"
OUT="${OUT:-$HOME/Documents/Deliverables.zip}"
OLD="$HOME/Documents/Deliverables-old"

cd "$PROJECT"
[ -f "$CSV_NAME" ] || { echo "Missing '$CSV_NAME' in this folder. Run pg_agent.report(...) in the notebook first."; exit 1; }
git rev-parse --git-dir >/dev/null 2>&1 || { echo "This folder is not a git repo."; exit 1; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
D="$WORK/Deliverables"
mkdir -p "$D/input 1" "$D/final output 1"

# input 1: the committed starting state (your edits are not committed)
git archive HEAD | tar -x -C "$D/input 1"

# final output 1: tracked files plus any new, non-ignored files, as they are on disk now
{ git ls-files -z; git ls-files -z --others --exclude-standard; } \
  | tr '\0' '\n' | grep -v -x -F "$CSV_NAME" | grep -v '\.DS_Store$' | sort -u \
  | while IFS= read -r f; do
      [ -f "$f" ] || continue
      mkdir -p "$D/final output 1/$(dirname "$f")"
      cp -p "$f" "$D/final output 1/$f"
    done

# final output 2: the CSV, keeping its original timestamp
cp -p "$CSV_NAME" "$D/$CSV_NAME"

if [ -f "$OUT" ]; then
  mkdir -p "$OLD"
  mv "$OUT" "$OLD/Deliverables-$(date +%Y%m%d-%H%M%S).zip"
fi
(cd "$WORK" && COPYFILE_DISABLE=1 zip -qrX "$OUT" Deliverables)

echo "input 1 = commit $(git rev-parse --short HEAD) ($(git log -1 --format=%s HEAD))"
echo "Changed files in final output 1:"
git status --short | grep -v -F "$CSV_NAME" || true
echo
unzip -l "$OUT" | grep -v '/$'
echo
echo "Created $(basename "$OUT")"
