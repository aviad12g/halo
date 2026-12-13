# Share one text encoder across ordered document batches

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): inkling2-small-data-processing-cpu16
- Best-use tracks: none
- Team lead: @aviad12g
- Branch of the public fork that holds the final code: pack-inkling

## What changed and why

Draft for paired measurement. Test whether sharing an unpadded encoder and skipping unused offsets reduces preparation time. Earlier evidence on existing branches describes the previous version.

## Acknowledgment

- Rules read and accepted by: @aviad12g, 2026-12-13
