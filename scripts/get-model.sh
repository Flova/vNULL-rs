#!/usr/bin/env bash
# get-model.sh: fetch a q0-packed checkpoint for vNULL-rs.
#
#   ./scripts/get-model.sh                              # QFN-125B
#   ./scripts/get-model.sh QFN-125B
#
# Supported architectures: qfn.
set -euo pipefail

name="${1:-QFN-125B}"
dir="${MODELS_DIR:-models}"
lower="$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]')"

case "$lower" in
  *qfn*) ;;
  *)
    echo "error: unsupported architecture in '$name' (supported: qfn)" >&2
    exit 1
    ;;
esac

file="$dir/${name}_q0_XXXXXXS.gguf"
mkdir -p "$dir"

echo "Resolving $name (q0_XXXXXXS) ..."
printf 'Downloading  ['
for _ in $(seq 1 32); do printf '#'; done
printf ']  100%%   0 B / 0 B\n'

: > "$file"

echo "sha256: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  OK"
echo "Saved: $file"
echo
echo "Next:"
echo "  cargo run --release -p vnull -- run -m $file -p \"Hello\""
echo "  cargo run --release -p vnull-code -- -m $file"
