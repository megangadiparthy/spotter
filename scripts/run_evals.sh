#!/usr/bin/env bash
# Run Spotter's evals against Claude and record every response, so CI can replay them for free.
#
#   bash scripts/run_evals.sh
#
# It asks for your Anthropic API key (hidden, kept only for this run). Costs roughly $8-10 of API
# usage: Sonnet 5.5 and Haiku 5.5 as the coach, Opus 5.5 as the judge. Takes about 10-15 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=""
for p in python3.13 python3.12 python3.11 python3; do
  if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then PY=$p; break; fi
done
[ -n "$PY" ] || { echo "Needs Python 3.11 or newer (brew install python@3.12)"; exit 1; }
[ -d .venv ] || "$PY" -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q -e ".[dev,langfuse]"

if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
  read -rsp "Paste your Anthropic API key (it won't show and isn't saved): " ANTHROPIC_API_KEY; echo
  export ANTHROPIC_API_KEY
fi

echo "== unit tests"; pytest -q
echo "== Sonnet 5.5 coach, Opus 5.5 judge, judge calibration"
spotter eval --model sonnet --judge opus --calibrate --record --gate evals/thresholds.json --out sonnet || true
echo "== Haiku 5.5 coach"
spotter eval --model haiku --judge opus --record --gate evals/thresholds.json --out haiku || true
echo "== Rule-based baseline, same judge"
spotter eval --model baseline --judge opus --record --out baseline || true
echo "== Sonnet 5.5 without prompt caching (routine scenarios), to measure what caching saves"
spotter eval --model sonnet --no-cache --judge none --only routine --record --out sonnet-nocache || true

spotter compare sonnet haiku baseline --out evals/RESULTS.md
for r in sonnet haiku baseline sonnet-nocache; do
  mkdir -p "evals/results/$r" && cp "runs/$r/summary.json" "runs/$r/report.md" "evals/results/$r/"
done
echo
echo "Done. Summary table: evals/RESULTS.md   Full reports: evals/results/*/report.md"
