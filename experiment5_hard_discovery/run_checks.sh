#!/bin/sh
# fast tests (no training): python -m pytest -q tests   (or, without pytest: python tests/run_plain.py)
cd "$(dirname "$0")" && (python -m pytest -q tests 2>/dev/null || python tests/run_plain.py)
