# PneumoniaDx-VL

Multimodal vision-language chest X-ray diagnosis, report extraction, rule-based label extraction, evaluation, and fusion pipeline built with PyTorch.

## Pipeline Modules (`src/`)
- `prepare_data.py`: Prepares balanced sample records (`data/balanced_pneumonia_sample.csv`, 400 rows: 200 positive, 200 negative).
- `vision_model.py`: DenseNet-121 vision classifier baseline.
- `train_vision.py`: Vision model training loop baseline.
- `generate_report.py`: Extracts and previews report text from `report` / impression / findings columns.
- `chexbert_labels.py`: Rule-based label extraction for pneumonia and thoracic findings.
- `evaluate.py`: Computes `TP`, `TN`, `FP`, `FN`, `Accuracy`, `Precision`, `Recall`, and `F1`.
- `fuse_models.py`: Combines rule-based text predictions with vision model probabilities (`TEXT_WEIGHT` and fallback support).

## Baseline Metrics (400 Rows, `section_impression`)
- `TP`: 123 | `TN`: 200 | `FP`: 0 | `FN`: 77
- `Accuracy`: 0.8075 | `Precision`: 1.0 | `Recall`: 0.615