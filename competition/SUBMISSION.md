# Muse Spark Open · Ordered text encoding

## Track

- Track: opt-meta
- Model: unsloth/Muse-Spark-Open-816B-A42B
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): muse-spark-open-data-processing-cpu16
- Best-use tracks: none
- Team lead: @aviad12g
- Branch of the public fork that holds the final code: pack-meta

## What changed and why

For packed raw text, worker threads share one read-only Hugging Face tokenizer. Each worker skips character offsets and builds its own Arrow array while the others encode. The map joins them in order after discarding invalid documents. Packing receives token IDs directly, without an intermediate attention mask.

## Result

Median throughput rose from **4,217.6 to 7,569.8 input rows per second** on FineWeb-Edu. Halo interleaved 4 runs per version on 16 pinned CPUs on one RTX PRO 6000 host. The packed token IDs and document lengths matched in every run and on clean checkouts.

## How to reproduce

Run this command from the repository root in the Halo 1.3.1 Blackwell image with fresh scratch and Hub caches for each checkout.

```bash
python scripts/benchmarks/reference/compare.py measure muse-spark-open-data-processing-cpu16
```

The [writeup](https://huggingface.co/spaces/AviadCoh/halo-pack-meta) includes the paired comparison command, versions and the [measured runs](result.json).

## Sources and limits

The six optimization tracks share one implementation. Each has a separate model-specific benchmark and result. The manifest pins Halo, the Muse Spark Open tokenizer, FineWeb-Edu and the data libraries.

This measures CPU preprocessing on one sample. Throughput depends on the CPU, text lengths and storage. No claim about training steps, chat or vision. Custom encoders retain the scalar path.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
