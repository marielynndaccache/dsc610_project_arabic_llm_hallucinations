# Arabic LLM factual reliability

**Does the Way We Write Arabic Affect Factual Reliability?**  
Marie-Lynn Daccache and Serena Rustom — DSC 610, Lebanese American University.

This project compares factual question answering on 265 matched questions in Modern Standard Arabic, Lebanese Arabic, and Lebanese Arabizi.

## Experiments

| Experiment | Model | Requested API identifier | Planned | Collected |
|---|---|---|---:|---:|
| Original (Groq) | Qwen | `qwen/qwen3.8-27b` | 795 | 795 |
| Original (Groq) | ALLaM | `allam-2-7b` | 795 | 795 |
| Exploratory (Google) | Gemini | `gemini-3.5-flash-lite` | 795 | 473 |
| Exploratory (Google) | Gemma | `gemma-4-31b-it` | 795 | 795 |

The fixed protocol uses independent zero-shot requests, temperature 0, a 256-token output limit and an explicit abstention instruction. The Google extension was added after the original run. Gemini collection ended at the API quota; 322 requests are missing, not scored as errors or abstentions. The archived manifests document provider-specific settings.

## Repository layout

- `src/arabic_llm/`: shared code, original Groq runner (`run_study.py`), exploratory Google runner (`google_extension.py`), scoring and review tools.
- Root XLSX/CSV: frozen dataset, prompts and validation audit. Kept at their original paths for compatibility.
- `experiment_results_two_models.zip`: original Groq archive (also used by the extension runner).
- `results/raw/gemini_gemma_final.zip`: completed Google archive, not the partial branch snapshot.
- `results/`: final labeled responses and reported tables.
- `analysis/analyze_ai_labels.py`: exact statistical analysis script used for the final four-model export.
- `figures/`, `docs/`: saved figures, report, annotation notes, submission change record.
- `tests/`: offline pipeline tests.

## Install and reproduce the analysis (no API keys needed)

Use Python 3.11 or 3.12 with a virtual environment. From the repository root on Windows Command Prompt:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -e ".[test,plots]"
python -m arabic_llm validate
python -m pytest -q
python analysis/analyze_ai_labels.py --input results/Combined_AI_Annotated_2858.csv --output recomputed_analysis
python analysis/verify_results.py
```

On macOS/Linux, use `python3 -m venv .venv` and `source .venv/bin/activate` instead of the first two commands. `verify_results.py` checks the saved response texts against the final labels and compares recomputed statistical CSVs against the archived tables. It does not make API calls.

## New inference (optional, may consume API quota)

Install the clients with `python -m pip install -e ".[inference]"`. Copy `.env.example` to `.env` locally and supply the required credentials. Never commit credentials.

```bash
python -m arabic_llm prepare
python -m arabic_llm run
python -m arabic_llm run-google
```

The first command is offline. The second and third initiate new provider calls after the runners' checks. The original archives are not extracted into the active `runs/` folders by default, so running inference will not simply reproduce the saved responses. The two run folders are separate and ignored by Git. Historical model IDs, quotas, and SDK behavior may change. Do not treat new outputs as the original experiment.

## Evaluation and statistics

Normalized exact matching and abstention rules were followed by AI-assisted semantic review of unmatched outputs. Independent human validation was not completed. The final 2,858 labeled responses include 62 ambiguous and five technical-generation outcomes, leaving 2,791 evaluable responses. Labels are provisional. See `docs/annotation_and_analysis_notes.md` and the report. The final analysis computes accuracy, factual error, abstention, answer coverage, conditional factual error, two-sided exact McNemar tests, paired bootstrap intervals (20,000 replicates, seed 42), and Holm adjustment separately for the original and exploratory testing families. The original CLI `analyze` command is for the earlier reviewer-file workflow; use the script above for the report's final statistics.

## Dataset attribution and sharing

The questions are adapted from [QCRI/ArabicCulturalQA](https://huggingface.co/datasets/QCRI/ArabicCulturalQA) (Hassan Bhatti and Alam, LREC 2026). The source and adaptations are distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) as recorded in the original repository. Preserve attribution and the applicable terms. Check provider output redistribution terms and review the archived records before public release. This copy is intended for private academic review.
