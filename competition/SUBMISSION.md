# Share one text encoder across ordered document batches

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: none
- Team lead: @aviad12g
- Branch of the public fork that holds the final code: pack-nemotron

## What changed and why

Draft for paired measurement. Test whether sharing an unpadded encoder and skipping unused offsets reduces preparation time. Earlier evidence on existing branches describes the previous version.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
