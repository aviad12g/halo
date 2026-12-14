# Keep Their Edits · Selective undo across longer histories

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
- Best-use tracks: none
- Team lead: @aviad12g
- Branch of the public fork that holds the final code: keep-their-edits

## What changed

Undoing the assistant’s changes to a shared record should preserve other people’s work. V3 predicts one scope and one surviving value per field. A fixed function combines the predicted letters into a patch. Qwen2.5 proposed lessons and demonstrations, Qwen3 reviewed them and replay checked the labels. The critic’s isolated effect was mixed.

After V2 struggled with longer logs, I added 8,192 replay-checked histories of two to twelve writes to its 8,192 conversations and trained from the same base. A control uses the same number of examples and steps, folding the prefix of each added history into the state before its final two writes. Token counts and targets can differ.

## Results

On 192 newly held-out five-field pairs, the base solved **0**, V2 solved **20** and [V3](https://huggingface.co/AviadCoh/keep-their-edits-v3) solved **179**. Both minimal patches must be exact. V3 changed a protected field in 8 of 384 records. Separate replay code solved 191 pairs with V3’s scope choice and 192 with V2’s. Across training seeds 421, 725 and 951 the two-write control solved 50, 36, 44 pairs and the longer histories solved 179, 159, 170.

Earlier tests informed the redesign. V3 solved 268/288 short pairs, 174/192 stress pairs and 204/240 simulations using public npm releases and fictional editors. The [interactive writeup](https://huggingface.co/spaces/AviadCoh/keep-their-edits-v2) includes V2, the stage described in the public post, plus V3 and unrelated-skill probes.

## Reproduce

From a clean checkout of this branch in Halo 1.3.1 Blackwell with one RTX PRO 6000, run the first two commands for evaluation. The third trains from scratch.

~~~bash
python competition/undo/evaluate_extended.py /tmp/check-base --model base
python competition/undo/evaluate_extended.py /tmp/check-extended --model AviadCoh/keep-their-edits-v3
bash competition/undo/run_extended.sh 421
~~~

The [data](https://huggingface.co/datasets/AviadCoh/keep-their-edits-v2-data) use depth/train for V3 and evaluation/mixed for the five-field test. With the linked dataset’s npm-ranges.txt, run <code>python competition/undo/compare_depth.py npm-ranges.txt</code> to rescore all saved model decisions on CPU. See [the evidence](undo/evidence) and [manifest](submission.yaml) for source revisions.

## Limits

The system expects named fields, known authors and absolute assignments. Scope errors can cause damage even with replay. Review patches before applying them.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
