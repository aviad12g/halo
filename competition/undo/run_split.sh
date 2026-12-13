#!/usr/bin/env bash
set -euo pipefail
arm=${1:-bounded}
seed=${2:-421}
case "$arm" in bounded|direct|mixdraft|directrevised|directfixed|mixfixed) ;; *) exit 2 ;; esac
case "$seed" in 421|725|951) ;; *) exit 2 ;; esac
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
root=/tmp/keep-edits
d=competition/undo
out="$root/$arm-$seed"
test ! -e "$out"
python "$d/split_decisions.py" "$arm"
python scripts/training/sft.py "$d/fields.yaml" --seed="$seed" --output_dir="$out"
adapter=$(find "$out" -name adapter_model.safetensors | sort | tail -1)
test -s "$adapter"
python "$d/evaluate_split.py" --model "$(dirname "$adapter")" --save "$root/proof/$arm-$seed" --historical
