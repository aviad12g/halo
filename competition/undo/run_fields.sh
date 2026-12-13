#!/usr/bin/env bash
# Run in a fresh Halo 1.3.1 container at the root of this checkout.
set -euo pipefail
arm=${1:-coached}
case "$arm" in
  standard|direct|coached) ;;
  *) echo "Choose standard, direct or coached" >&2; exit 2 ;;
esac
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
root=/tmp/keep-edits
d=competition/undo
if [ -e "$root/$arm" ]; then echo "Choose a fresh container for this arm" >&2; exit 1; fi
python "$d/lessons.py"
python "$d/field_actions.py"
cp "$root/$arm-fields.jsonl" "$root/train.jsonl"
python scripts/training/sft.py "$d/fields.yaml" --output_dir="$root/$arm"
adapter=$(find "$root/$arm" -name adapter_model.safetensors | sort | tail -1)
test -s "$adapter"
python "$d/select_actions.py" --model "$(dirname "$adapter")" --save "$root/proof/$arm"
