# Nemotron 3.5 Lightning · Ordered text encoding

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: none
- Team lead: @aviad12g
- Branch of the public fork that holds the final code: pack-nemotron

## What changed and why

For packed raw text, worker threads share one read-only Hugging Face tokenizer. Each worker skips character offsets and builds its own Arrow array while the others encode. The map joins them in order after discarding invalid documents. Packing receives token IDs directly, without an intermediate attention mask.

## Result

Median throughput rose from **4,457.3 to 7,817.4 input rows per second** on FineWeb-Edu. Halo interleaved 4 runs per version on 16 pinned CPUs on one RTX PRO 6000 host. The packed token IDs and document lengths matched in every run and on clean checkouts.

## How to reproduce

Run this command from the repository root in the Halo 1.3.1 Blackwell image with fresh scratch and Hub caches for each checkout.

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

The [writeup](https://huggingface.co/spaces/AviadCoh/halo-pack-nemotron) includes the paired comparison command, versions and the [measured runs](result.json).

## Sources and limits

The six optimization tracks share one implementation. Each has a separate model-specific benchmark and result. The manifest pins Halo, the Nemotron 3.5 Lightning tokenizer, FineWeb-Edu and the data libraries.

This measures CPU preprocessing on one sample. Throughput depends on the CPU, text lengths and storage. No claim about training steps, chat or vision. Custom encoders retain the scalar path.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
