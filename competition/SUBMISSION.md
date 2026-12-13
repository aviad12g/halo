# One mask value per document

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @aviad12g
- Branch of the public fork that holds the final code: work

## What changed and why

Halo’s offline raw-text processor emits an all-ones mask for each real document and a zero for a rejected row. The batched Arrow filter in halo/data/preprocessed/tokenization.py checks the first mask value and treats empty masks as invalid. This keeps the tokenizer unchanged and avoids converting entire token and mask lists back to Python in a second worker pool.

## Result

The whole FineWeb-Edu sample went from **4,050,799.3 to 4,843,787.8 text tokens/s (+19.58%)**.
All input, batch digest, cold launch and whole launch checks passed. Median launch time fell from 41.1 to 36.9 seconds.
The kit pinned 16 CPUs on a single RTX PRO 6000 host and interleaved three cold runs per version after one warm-up each.
The sample is fixed and the row has no random seed.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

Allow 2 minutes per clean checkout in Halo 1.3.1. Compare the output digests with separate empty scratch directories.
See the [writeup](https://huggingface.co/spaces/AviadCoh/halo-text-filter) for the paired run and [result.json](result.json) for all repeats.

## What it builds on

[White Circle Halo 1.3.1 and its reference kit](https://github.com/whitecircle/halo/tree/b9da225f323f6deb8153d9db6b7fc401abca8b73) · [Qwen3-4B-Instruct-2507 tokenizer](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [FineWeb-Edu sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) · [Hugging Face Datasets 5.2.0](https://github.com/huggingface/datasets/tree/5.2.0) · [Apache Arrow 24.0.0](https://github.com/apache/arrow/tree/apache-arrow-24.0.0)

## Limits

Only offline raw-text filtering was optimized. The first-value test depends on unpadded, uniform masks. Chat and vision still use the general predicate. This measures one tokenizer on one CPU host and makes no claim about GPU training speed.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
