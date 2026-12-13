# Keep Their Edits · Separate scope from history

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
- Best-use tracks: none
- Team lead: @aviad12g
- Branch of the public fork that holds the final code: keep-their-edits

## What changed and why

A shared record can have the same current state and two different correct undo actions. I trained one rank-8 adapter to decide which fields the request covers and which value would survive in each field. A fixed function combines the predicted letters into a patch. Qwen2.5-7B-Instruct proposed demonstrations and lesson plans. Qwen3-4B-Instruct-2507 reviewed errors and request wording. Replay verified all patches and supplied missing history labels.

## Result

On the same 288 new pairs the base solved **3**, the previous adapter with its original interface solved **89** and the submitted system solved **256**. Both minimal patches must be exact. The submitted adapter changed a protected value in 32 of 576 records. Across three training seeds the blended plan solved 256, 231 and 254 pairs. Direct feedback with draft wording solved 246, 246 and 244. This gives little evidence for a consistent critic advantage.

The submitted adapter solved 37/192 pairs with longer histories and four fields. See the [interactive writeup](https://huggingface.co/spaces/AviadCoh/keep-their-edits-v2) for all controls, a failed exception, limitations and sources. The full [prediction files and independent replay](undo/evidence) are included.

## How to reproduce

From the repository root in the Halo 1.3.1 Blackwell image, evaluate the base and submitted model, then retrain from scratch in a fresh container on one RTX PRO 6000.

```bash
python competition/undo/evaluate_split.py
python competition/undo/evaluate_split.py --model AviadCoh/keep-their-edits-v2
bash competition/undo/run_split.sh bounded 421
```

The training command regenerates the [dataset](https://huggingface.co/datasets/AviadCoh/keep-their-edits-v2-data). Run `python competition/undo/compare_plans.py split` to check recorded predictions without a GPU.

## Sources and limits

The manifest pins Halo, NVIDIA Nemotron and the two Qwen models. All examples are synthetic. The method assumes known authors, absolute assignments and named fields. The simulator shows the target state to the teacher on revisions. The student sees only visible history and requests at evaluation.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
