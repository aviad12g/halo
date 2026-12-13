# Inkling 2 Small · Pack raw text without temporary masks

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): inkling2-small-data-processing-cpu16
- Best-use tracks: none
- Team lead: @aviad12g
- Branch of the public fork that holds the final code: pack-inkling

## What changed and why

For packed raw text, the encoder drops invalid documents and writes only ordered token ID lists. The existing packer would discard the attention mask. This removes both the temporary mask column and the second pass that read it to filter documents. The tokenizer, EOS policy and packer are unchanged.

## Result

Median throughput rose from **2,664.7 to 3,511.4 input rows/s** on FineWeb-Edu. Halo ran three interleaved repetitions per version on 16 pinned CPUs on one RTX PRO 6000 host. Both clean checkouts returned the same digest of packed IDs and document lengths. The fixed sample has no random seed.

## How to reproduce

Run this command from the repository root in the Halo 1.3.1 Blackwell image with separate empty scratch and Hub caches for each checkout.

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

The [writeup](https://huggingface.co/spaces/AviadCoh/halo-pack-inkling) has the paired comparison command. See the [benchmark](result.json) and [fresh runs](reproduction.txt).

## Sources and limits

This implementation is shared by the Meta and Inkling entries. Each uses its own tokenizer and official benchmark. The manifest pins Halo, the Inkling 2 Small tokenizer, FineWeb-Edu and the data libraries.

This is a CPU measurement on one host with the pinned best-fit decreasing recipe. Results depend on the text, workers and storage. There is no measured GPU training gain. Chat, vision and unpacked data do not use the compact map.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
