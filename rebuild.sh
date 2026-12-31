#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --check --quiet SHA256SUMS
mkdir -p paper/tables paper/figures
export PYTHONPATH=src:scripts
python3 paper/validation_report.py
python3 paper/matched_report.py
python3 paper/revision_report.py
python3 paper/cap_report.py
python3 paper/allocation_report.py
python3 paper/decoder_report.py
python3 paper/allocation_figure.py
python3 paper/routing_figure.py
python3 scripts/paper_cost_report.py
python3 scripts/paper_headroom_figure.py
make -C paper
