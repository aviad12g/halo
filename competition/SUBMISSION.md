# Share one text encoder across ordered document batches

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: none
- Team lead: @aviad12g
- Branch of the public fork that holds the final code: pack-mistral

## What changed and why

Draft for paired measurement. Test whether sharing an unpadded encoder and skipping unused offsets reduces preparation time. Earlier evidence on existing branches describes the previous version.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
