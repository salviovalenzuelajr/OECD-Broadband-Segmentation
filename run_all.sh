#!/usr/bin/env bash
set -e
python -m src.eda
python -m src.experiments
python -m src.explain
python -m src.audit
pytest -q tests
