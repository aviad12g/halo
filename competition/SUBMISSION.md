# Qwen3 4B · Ordered text encoding

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @aviad12g
- Branch of the public fork that holds the final code: work

## What changed and why

For packed raw text, worker threads share one read-only Hugging Face tokenizer. Each worker skips character offsets and builds its own Arrow array while the others encode. The map joins them in order after discarding invalid documents. Direct tokenization builds the required all-ones masks from Arrow offsets.

## Result

Median throughput rose from **3,972,284.4 to 6,593,816.4 text tokens per second** on FineWeb-Edu. Halo interleaved 4 runs per version on 16 pinned CPUs on one RTX PRO 6000 host. The token IDs matched in every run and on clean checkouts.

## How to reproduce

Run this command from the repository root in the Halo 1.3.1 Blackwell image with fresh scratch and Hub caches for each checkout.

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

The [writeup](https://huggingface.co/spaces/AviadCoh/halo-text-filter) includes the paired comparison command, versions and the [measured runs](result.json).

## Sources and limits

The six optimization tracks share one implementation. Each has a separate model-specific benchmark and result. The manifest pins Halo, the Qwen3 4B tokenizer, FineWeb-Edu and the data libraries.

This measures CPU preprocessing on one sample. Throughput depends on the CPU, text lengths and storage. No claim about training steps, chat or vision. Custom encoders retain the scalar path.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
