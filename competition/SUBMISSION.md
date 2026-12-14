# Keep Their Edits · Selective undo across longer histories

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
- Best-use tracks: none
- Team lead: @aviad12g
- Branch of the public fork that holds the final code: keep-their-edits

## What changed

Undo the assistant’s edits without overwriting other people’s work. Qwen2.5 proposed lessons and examples. Qwen3 reviewed them, and code replay checked the labels. The critic’s isolated effect was mixed. I added 8,192 histories of two to twelve writes to the original 8,192 conversations, then trained a new Nemotron LoRA with Halo. The model chooses the scope and each field’s surviving value. A fixed function assembles the patch.

## Results

Both patches must be minimal and exact. On 192 new five-field pairs the base solved **0**, V2 solved **20** and [V3](https://huggingface.co/AviadCoh/keep-their-edits-v3) solved **179**. V3 changed a protected field in 8 of 384 records. Across training seeds 421, 725 and 951 the mixed histories solved 179, 159 and 170 pairs. A control that kept only the last two writes of each added history solved 50, 36 and 44. Training steps matched. Token counts and targets could differ.

With only scope predicted and code replaying edits, the base solved 185 pairs, V2 solved 192 and V3 solved 191. Prefer replay when available. V3 expects named fields, known authors and absolute assignments. Its exact answers on unrelated free-response probes fell from the base’s 173/256 to 132/256. Review patches before applying them.

## Reproduce

On one RTX PRO 6000 in Halo 1.3.1 Blackwell, the [manifest](submission.yaml) command runs both models. It fetches this same evaluator at a fixed revision into fresh scratch so it also works on upstream Halo.

~~~bash
bash -ec 'd=$(mktemp -d)
git -C "$d" init -q
git -C "$d" fetch -q --depth=1 https://github.com/aviad12g/halo.git 3234528cc1a3f83be62a99ff418c4c1a2df29b55
git -C "$d" checkout -q FETCH_HEAD -- competition/undo
hf download AviadCoh/keep-their-edits-v3 adapter_config.json adapter_model.safetensors --revision 804dc63180183ae17c0920ad6e991b81cb7ceb6d --local-dir "$d/v3"
echo "Base"
python "$d/competition/undo/evaluate_extended.py" "$d/base-scores" --model base
echo "V3"
python "$d/competition/undo/evaluate_extended.py" "$d/v3-scores" --model "$d/v3"
echo "Saved decisions in $d"'
~~~

Train with `bash competition/undo/run_extended.sh 421` from a fresh container on this branch. The [data](https://huggingface.co/datasets/AviadCoh/keep-their-edits-v2-data), [saved decisions](undo/evidence/depth), [replay checks](undo/evidence/command-replay.txt) and [interactive writeup](https://huggingface.co/spaces/AviadCoh/keep-their-edits-v2) cover the V2 experiment in the public post and the V3 extension.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
