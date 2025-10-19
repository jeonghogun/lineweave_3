#!/usr/bin/env bash
set -euo pipefail
python -m src.p0.run_p0 --corpus data/corpus.txt --outdir artifacts/p0 --manifest manifest.json ${1:-}

