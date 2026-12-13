# Share one text encoder across ordered document batches

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @aviad12g
- Branch of the public fork that holds the final code: work

## What changed and why

Draft for paired measurement. Test whether sharing an unpadded encoder and skipping unused offsets reduces preparation time. Earlier evidence on existing branches describes the previous version.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
