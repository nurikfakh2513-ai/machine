# Predicting Consumer Intentions to Purchase More Refurbished Products (MLDA CW1)

Individual coursework for **Machine Learning and Data Analytics (6COSC017C-n)**, Westminster International University in Tashkent. Student ID **00017610**.

**Status:** Phases 00–10 complete. The notebook covers data validation, the leakage audit, EDA, cleaning, pipelines, five tuned models, final test evaluation, cross-country robustness and interpretation. The Streamlit app, deployment and report follow in Phases 11–14.

## Research question

To what extent can psychological motivations, economic barriers, social influences and existing consumer behaviours classify consumers' willingness to purchase more refurbished products, and how reliably do these predictions generalise across countries?

**Target:** `27.4future_refurb`, the answer to *"How much do you consider to engage in the future with … I purchase refurbished products"*:
- 1 = would consider doing it more (74.5%);
- 0 = would not consider doing it (25.5%).

## Data

CircoMod consumer circular-economy survey, NTNU: Germany, Italy, India and South Africa, N = 4,216, collected March–April 2024. Licensed CC BY 4.0. The full citation and file list are in [DATA_SOURCES.md](DATA_SOURCES.md). All three raw files match the MD5 checksums published on Zenodo.

## Main results (independent test set, 844 respondents)

| Model | Macro-F1 | Balanced accuracy | ROC-AUC |
|---|---|---|---|
| Majority-class baseline | 0.427 | 0.500 | 0.500 |
| Logistic regression (L1) | 0.726 | 0.727 | 0.819 |
| **Random forest (selected)** | **0.723** | **0.730** | **0.827** |
| XGBoost | 0.712 | 0.702 | 0.807 |

- The model was selected on development cross-validation with a pre-specified one-standard-error rule.
- 95% bootstrap CI for the random forest's macro-F1: 0.688–0.756.
- Leave-one-country-out ROC-AUC is 0.74–0.86, a mean loss of at most 0.018 against models that saw the country.

## Project structure

```
mlda-cw1-refurbishment-intention/
├── MLDA_CW1_refurbishment.ipynb   main notebook, Phases 00-10 (Run All, about 5-10 min)
├── src/
│   ├── config.py                  paths and constants (target, random_state, split sizes)
│   ├── data.py                    loading with the correct encoding, MD5 checksum, codebook
│   ├── features.py                deterministic cleaning and feature engineering, feature groups
│   └── modeling.py                preprocessing pipelines, models, metrics, thresholds, bootstrap
├── data/
│   ├── raw/                       original Zenodo files (never edited)
│   └── processed/                 split ids and the engineered development/test tables
├── outputs/
│   ├── figures/                   all figures (p01_... to p10_...)
│   ├── tables/                    all result tables and the validation protocol
│   └── models/                    frozen pipelines (joblib) and model_metadata.json
├── tests/                         basic pipeline tests (Phase 12)
├── pyproject.toml, uv.lock        dependencies and exact locked versions
├── requirements.txt               the same locked versions in pip format
├── DATA_SOURCES.md                dataset citation and licence
└── LICENSE                        MIT licence for the code
```

## Set up the environment

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12. If Python 3.12 is missing, uv downloads it.

```
python -m pip install uv
python -m uv sync
```

`uv sync` creates `.venv` with the exact versions in `uv.lock`.

Without uv, create a Python 3.12 virtual environment and run `pip install -r requirements.txt ipykernel`.

## Run the notebook

1. Open the project folder in VS Code.
2. Open `MLDA_CW1_refurbishment.ipynb`.
3. Choose the `.venv` kernel.
4. Click **Run All**.

Every figure, table and model is regenerated under `outputs/`. With `random_state = 42` everywhere, results repeat exactly, apart from possible last-decimal differences between operating systems.

## Run the app

The Streamlit app is added in Phase 11.

## Licences

- **Code:** MIT. See [LICENSE](LICENSE).
- **Data** in `data/raw/`: CC BY 4.0. It belongs to the dataset authors. See [DATA_SOURCES.md](DATA_SOURCES.md).
