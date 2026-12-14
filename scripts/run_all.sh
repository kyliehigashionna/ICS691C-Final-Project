#!/usr/bin/env bash
# Run the whole pipeline headless: train 3 models x 3 seeds, translate with NLLB,
# score (BLEU, chrF, bootstrap), run the LLM judge, and save results_bundle/.
# About 1.5-2 hours on one A100.
#
# Section 7 (LLM judge) needs Azure OpenAI credentials in the environment:
#   export AZURE_OPENAI_KEY=...
#   export AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
# Without them the run stops at section 7, because it cannot ask for them headless.
# NOTE: section 8 overwrites results_bundle/ (the reported results). Back it up first if you want to keep it.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f data/jpn.txt ] || bash scripts/download_data.sh

if [ -z "${AZURE_OPENAI_KEY:-}" ] || [ -z "${AZURE_OPENAI_ENDPOINT:-}" ]; then
  echo "WARNING: AZURE_OPENAI_KEY / AZURE_OPENAI_ENDPOINT not set; the run will stop at section 7 (LLM judge)."
fi

mkdir -p outputs
jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 \
  --output-dir outputs \
  --output ICS691_Final_Project_Code.executed.ipynb \
  ICS691_Final_Project_Code.ipynb

echo "Done. Executed notebook: outputs/ICS691_Final_Project_Code.executed.ipynb"
echo "Results: results_bundle/"
