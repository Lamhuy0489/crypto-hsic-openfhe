# Leipzig ECG beat-level tabular dataset

## Corrected source processing

The canonical source is the Leipzig Heart Center ECG database with 29 children and 10 adults. The corrected builder processes all 39 records and retains `subject_id`; the original local table must not be used for paper results because it selected only part of the records, excluded most documented abnormal symbols and used a row-random split.

Run the builder from the repository root:

```bash
python3 "Heart ecg/build_ecg_dataset.py" \
  --raw-dir "/path/to/leipzig-heart-center-ecg-database-arrhythmias-in-children-and-patients-with-congenital-heart-disease-1.0.0" \
  --output "Heart ecg/ecg_beats_features_full.csv"
```

The builder reads lead I at 977 Hz and extracts a 0.6-second window around each classifiable beat. Rhythm markers (`+`), signal-quality markers (`~`) and unclassifiable beats (`Q`) are excluded as classification rows. The 113,924 documented classifiable beats yield 113,846 usable rows after removing the first and last RR-context beat of each record.

## Binary target

- `Target_Abnormal = 0`: symbol `N` with an empty auxiliary annotation.
- `Target_Abnormal = 1`: every other documented classifiable beat, including `N` with `N-Prex`, tachycardia `X`, paced, bundle-branch, premature, junctional and fusion beats.

The corrected table contains 37,153 normal and 76,693 abnormal beats. One obvious source typo for x007 age (`.14.3`) is parsed as 14.3 and recorded in the audit JSON.

## Files

- `ecg_beats_features_full.csv`: 32 raw model features, seven audit metadata columns and the target.
- `ecg_beats_features_full.summary.json`: checksum, label definition and per-subject counts.
- `ecg_beats_features_selected_20.csv`: the 20-input raw table selected from outer-development subjects only; metadata and `subject_id` remain present.
- `ecg_beats_features_selected_20.selection.json`: selected input names and selection scope.
- `legacy/extracted_ecg_features_optimized_20.csv`: deprecated legacy table; retained only for comparison, not paper experiments.

Metadata columns (`subject_id`, `record_id`, `cohort`, `diagnosis`, `beat_sample`, `beat_symbol`, `beat_aux`) are never model inputs.

## Split and preprocessing contract

The outer 80/20 split is group-disjoint by `subject_id`. All imputation, QuantileTransformer fitting and ExtraTrees feature selection use outer-development subjects only. The ECG loss and feature selector give every training subject equal total weight so long recordings do not dominate short recordings.

The selected plaintext MLP configuration and complete audit artifacts are under `experiments/plaintext/results/ecg/tune/`. The last layer has one output and returns a logit. Sigmoid and thresholding are performed in plaintext; under HE the client applies them after decrypting the logit.
