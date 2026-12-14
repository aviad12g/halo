#!/usr/bin/env bash
set -euo pipefail
seed=${1:-421}
case "$seed" in 421|725|951) ;; *) exit 2 ;; esac
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
root=/tmp/keep-edits
d=competition/undo
mode=extended
flags=()
if [[ "${SUFFIX:-0}" == 1 ]]; then
  mode=suffix
  flags+=(--suffix)
fi
out="$root/$mode-$seed"
test ! -e "$out"
python "$d/extended.py" "$root/train.jsonl" "${flags[@]}"
sha256sum "$root/train.jsonl"
python scripts/training/sft.py "$d/fields.yaml" --seed="$seed" --output_dir="$out"
adapter=$(find "$out" -name adapter_model.safetensors | sort | tail -1)
test -s "$adapter"
python "$d/evaluate_extended.py" "$root/proof/$mode-$seed" --model "$(dirname "$adapter")" "${@:2}"
