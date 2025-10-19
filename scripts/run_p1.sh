#!/usr/bin/env bash
set -euo pipefail
python -m src.p1.run_p1 --emb data/embeddings.npy --vocab data/vocab.txt --anchors data/anchors.json --outdir artifacts/p1 --manifest manifest.json

