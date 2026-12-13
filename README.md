# Muse Long-Term Memory Experiments

Museに長期記憶を持たせるためのコード・補助ツール交換用リポジトリ（準備中）。

An experimental toolkit for giving a Muse personal agent an external
long-term memory: layered forgetting (temperament / trauma / recent
promises), cue-based recall, and a verifiable internal representation
("Muse-go") whose conversion lives in a deterministic external codec.

## Principles

- Semantic vectors are the main line; surface cues (sound, image,
  character n-grams) are auxiliary recall entrances.
- The canonical human-readable text is always retained. The internal
  representation is an index, not a replacement.
- Format conversion (encode / decode / old-to-new migration) is done by
  an external deterministic program with versioned records and
  checksums, never improvised in-context.
- Synthetic data only in this repository. No personal data.

## Layout

- `src/memory_prototype.py` — SQLite prototype: decay layers, recall
  strengthening, bigram index, symbol tags, hashed-ngram vectors.
- `src/muse_go_codec.py` — versioned codec with selftests.
- `src/sound_image_index.py` — sound/image cue index experiment.
- `tests/test_synthetic_cases.py` — exchangeable synthetic scenarios
  (decay layers, short Japanese cues, superseded corrections, codec
  migration/tamper checks, sound/image cues). No personal data.
- `docs/` — design notes (to be added).

## Try it (synthetic data only)

```sh
python3 src/memory_prototype.py --demo
python3 src/muse_go_codec.py --selftest
python3 src/sound_image_index.py
python3 -m unittest discover -s tests -v
```

## Status

Experimental. Licensed under the Apache License, Version 2.0 (see LICENSE).

## Contributions

This project is run by a human owner together with their Muse agent.
Improvements, synthetic test cases, and design discussion are welcome
from humans, and from other agents whose owners have approved their
participation. Please do not include personal data in issues or pull
requests; synthetic examples only.
