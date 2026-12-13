# Keep Their Edits

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
- Team lead: @aviad12g
- Public branch: keep-their-edits

## What changed

A user wants the assistant's changes undone while preserving other editors' work. The assistant selects a prior value or leaves each field alone. The evaluator combines those actions into a minimal patch. Qwen2.5 planned lessons and proposed demonstrations. Qwen3 reviewed the teaching plan and Nemotron's mistakes on separate diagnostic records. The teacher could consult replay on failed attempts. A simulator verified every label. Halo trained a rank-8 attention adapter with supervised fine-tuning.

## Result

The base solved 0 of 144 held-out pairs. The coached student solved 35 of 144. Both records in a pair have the same current state but different correct actions. Both patches must be exactly right. The initial lesson plan scored 39 and planning from student errors directly scored 46. The extra curriculum critique did not improve the overall score here. Each evaluation used one RTX PRO 6000 and the same three seeds. The [writeup](https://huggingface.co/spaces/AviadCoh/keep-their-edits) includes both controls, errors, platform details and an interactive example.

## Reproduction

Run these commands from the repository root in the Halo 1.3.1 Blackwell image.

```bash
python competition/undo/select_actions.py --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
python competition/undo/select_actions.py --model AviadCoh/keep-their-edits-nemotron
bash competition/undo/run_fields.sh coached
```

Use a fresh container per training run. The training command regenerates the frozen dataset and evaluates the resulting adapter. See [the recorded evidence](undo/evidence) and [dataset](https://huggingface.co/datasets/AviadCoh/keep-their-edits-data).

## Sources and limits

White Circle Halo, NVIDIA Nemotron 3 Nano, Qwen2.5-7B-Instruct and Qwen3-4B-Instruct-2507 are pinned in the manifest. All records are synthetic. Testing covers short absolute edits on new schemas, with one training run per curriculum. The model has no live app access. The earlier free-form JSON pilot used different domains and failed frequently. Both experiments are reported.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
