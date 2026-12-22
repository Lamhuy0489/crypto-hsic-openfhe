# Datasets Setup Guide (`data/`)

Raw dataset CSV files are **not committed** to this repository to comply with PhysioNet credentialed data use agreements (MIMIC-IV) and third-party dataset licensing terms. Follow the official sources below and place the four CSV files in this directory (`data/`).

| Dataset | Expected Filename | Samples ($n$) | Features ($d$) | Positive Rate | Official Source |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **MIMIC-IV (ICU Mortality)** | `mimic_icu_mortality_cfe_12671.csv` | 12,671 | 40 | 41.95% | [PhysioNet MIMIC-IV](https://physionet.org/content/mimiciv/) (Johnson et al., *Scientific Data* 2023, DOI: `10.1038/s41597-022-01899-x`; PhysioNet: Goldberger et al., *Circulation* 2000; Pollard et al., *Nature Health* 2026) |
| **Leipzig Heart Center ECG** | `extracted_ecg_features_optimized_20.csv` | 21,460 | 20 | 3.00% | [PhysioNet Leipzig Heart Center ECG-Database v1.0.0](https://physionet.org/content/leipzig-heart-center-ecg/) (Klehs et al., *PhysioNet* 2025, DOI: `10.13026/7a4j-vn37`, ODC-BY v1.0) |
| **UCI Adult Census 48K** | `adult_census_openml_48k.csv` | 45,222 (clean) | 41 | 24.78% | [UCI ML Repository (ID 2)](https://archive.ics.uci.edu/dataset/2/adult) / OpenML `adult` (Becker & Kohavi, 1996, DOI: `10.24432/C5XW20`) |
| **FICO HELOC** | `fico_heloc_xai_10k.csv` | 9,871 (clean) | 23 | 52.03% | [FICO Explainable ML Challenge](https://community.fico.com/s/explainable-machine-learning-challenge) (FICO / NeurIPS 2018) |

## Split-First Anti-Leakage Protocol

All training and evaluation scripts (`experiments/exp005`, `exp007`, `exp010`, `exp011`) strictly enforce:
1. **Stratified `70 / 15 / 15` train / validation / test split** *before* any statistics or scaling are computed.
2. `QuantileTransformer` (Gaussian normal output, clipped to `[-4.5, 4.5]`) and `OneHotEncoder` are fit **exclusively on the training split**.
3. Class imbalance (notably 3.00% positive rate in Leipzig ECG) is handled via BCE `pos_weight` rather than pre-split SMOTE.
