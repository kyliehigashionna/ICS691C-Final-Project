# Does linguistic similarity affect transfer learning in neural machine translation?

ICS 691 final project · Kylie Higashionna

Two pretrained Helsinki-NLP translation models with the same Transformer-big architecture,
**English→Korean** and **English→French**, are fine-tuned under identical conditions to translate
**English→Japanese**. Korean shares Japanese word order (subject–object–verb) and grammatical
particles; French does not. The question is whether the Korean-pretrained model transfers better.

**Hypothesis:** en-ko gets a significantly higher BLEU score than en-fr (one-sided paired bootstrap, p < 0.05).

## Results

Held-out test sets, mean ± std over 3 runs (seeds 41–43, each with its own 80/10/10 split; 9,589 test sentences per run).

| Model | BLEU | chrF |
|---|---|---|
| en-ko (Korean-pretrained, fine-tuned) | **40.51 ± 0.13** | **43.49 ± 0.18** |
| en-fr (French-pretrained, fine-tuned) | 39.54 ± 0.19 | 42.64 ± 0.26 |
| scratch (same architecture, random init) | 38.52 ± 0.51 | 41.39 ± 0.45 |
| NLLB-200 distilled 600M (not fine-tuned) | 24.51 ± 0.15 | 30.91 ± 0.18 |

- en-ko beat en-fr by 0.88–1.14 BLEU, significant in all 3 runs (p ≤ 0.0005). **Hypothesis supported**, but the effect is small.
- An LLM judge (GPT-5.4 mini, 100 blinded test sentences) rated en-ko and en-fr the same (Wilcoxon p ≥ 0.64), and both pretrained models more accurate than scratch (p ≈ 0.01).
- NLLB scored lowest on BLEU but highest with the LLM judge: its wording differs from the Tatoeba references.

The full write-up is in [`report/`](report/).

## Repository layout

```
.
├── ICS691_Final_Project_Code.ipynb   # the whole pipeline, with outputs from the reported run
├── requirements.txt                  # Python dependencies (install PyTorch first)
├── scripts/
│   ├── download_data.sh              # fetches data/jpn.txt
│   └── run_all.sh                    # runs the notebook end to end, headless
├── data/                             # jpn.txt goes here (not committed; see data/README.md)
├── results_bundle/                   # saved results of the reported run (CSV/JSON)
└── report/                           # written report (PDF)
```

## Pipeline (notebook sections)

1. **Setup:** seeds, model ids, device (CUDA, Apple MPS or CPU).
2. **Data:** load Tatoeba `jpn.txt`, NFKC-normalize, drop blanks/duplicates (117,020 pairs), split 80/10/10 **by unique English sentence** so all translations of a sentence stay in one split; test sentences are scored against all their references.
3. **Models and tokenizer:** confirm en-ko and en-fr share an architecture; replace both vocabularies with the FuguMT English–Japanese tokenizer (32,001 tokens); give en-ko, en-fr and scratch identical new embeddings (std 0.0415, same seed; checked with `torch.equal`).
4. **Training setup:** Stage 1 trains only the new embeddings (5 epochs, LR 1e-4); Stage 2 trains all layers (≤10 epochs, LR 2e-4, early stopping on validation loss, best epoch restored). Batch 64, max length 64, weight decay 0.01, bf16.
5. **Experiments:** 3 models × 3 seeds.
6. **Evaluation:** NLLB-200 translations; BLEU (sacreBLEU, `ja-mecab`) and chrF; Koehn's paired bootstrap (10,000 resamples).
7. **LLM judge:** GPT-5.4 mini via Azure OpenAI rates accuracy, fluency and word order (1–5) on 100 test sentences, model order blinded; Wilcoxon signed-rank tests.
8. **Save results** to `results_bundle/`.

The Stage 2 learning rate was chosen by a grid search on the seed-42 validation set (table in the notebook, after the `CONFIG` cell, and in the report).

## How to reproduce

Tested with Python 3.12 on Linux with one NVIDIA A100 (bf16). Training takes about 25 min per pretrained model and 21 min for scratch, so about 1.5–2 hours for all runs.

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install torch            # pick the command for your GPU at https://pytorch.org/get-started/locally/
pip install -r requirements.txt

# 2. Data
bash scripts/download_data.sh

If `download_data.sh` fails (ManyThings.org sometimes blocks scripted downloads with HTTP 406),
download `jpn-eng.zip` in a browser from https://www.manythings.org/anki/ and unzip `jpn.txt` into `data/`.

# 3. Credentials for the LLM judge (section 7 only)
export AZURE_OPENAI_KEY=...
export AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/

# 4. Run everything
bash scripts/run_all.sh
```

Or open `ICS691_Final_Project_Code.ipynb` in Jupyter / VS Code and run the cells in order. 

**Note:** Section 8 deletes and rewrites `results_bundle/`, which holds the reported results.
Copy it first (`cp -r results_bundle results_bundle_reported`) if you want to keep them.
Without Azure credentials, `run_all.sh` stops at section 7 (LLM judge), so section 8 never runs.
To rerun without credentials, open the notebook and run sections 1–6 by hand.
The saved judge scores are in `results_bundle/llm_scores.json`.

**Reproducibility.** Each seed fixes the data split, embedding initialization and training randomness. GPU kernels and bf16 are not bit-for-bit deterministic, so retrained scores can differ slightly (in the second decimal) from the saved ones. The LLM judge runs at temperature 0, but API models may change over time.

## Results bundle

| File | Contents |
|---|---|
| `config.json` | training settings |
| `training_summary.csv`, `val_loss_curves.csv` | validation loss per run and per epoch |
| `bleu_chrf_per_seed.csv`, `bleu_chrf_summary.csv` | test BLEU and chrF |
| `bootstrap_tests.csv` | paired bootstrap differences, 95% CIs, p-values |
| `test_translations.csv` | every model's translation of every test sentence |
| `items_df.csv`, `key_df.csv`, `llm_scores.json` | blinded judge items, unblinding key, raw scores |
| `rating_means.csv`, `llm_tests.csv` | mean judge ratings and Wilcoxon tests |

## Models and data

- [`Helsinki-NLP/opus-mt-tc-big-en-ko`](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-ko), [`Helsinki-NLP/opus-mt-tc-big-en-fr`](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-fr)
- [`staka/fugumt-en-ja`](https://huggingface.co/staka/fugumt-en-ja) (tokenizer only)
- [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M)
- Tatoeba English–Japanese pairs via [ManyThings.org](https://www.manythings.org/anki/) (CC BY 2.0)
