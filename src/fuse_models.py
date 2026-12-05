from pathlib import Path
import re
import pandas as pd

# Yahan apni values asani se badlein:
VISION_PROB = 0.5
TEXT_WEIGHT = 0.6

CSV_PATH = Path("data/balanced_pneumonia_sample.csv")
TEXT_COLS = ["section_impression", "section_findings", "report", "section_narrative"]
LABEL_COLS = ["Label", "label", "pneumonia", "Pneumonia"]


def pick_text_column(df: pd.DataFrame) -> str | None:
    for col in TEXT_COLS:
        if col in df.columns and df[col].notna().any():
            return col
    return None


def pick_label_column(df: pd.DataFrame) -> str | None:
    for col in LABEL_COLS:
        if col in df.columns and df[col].notna().any():
            return col
    return None


def predict_pneumonia_rule(text: str) -> int:
    t = str(text).lower()
    negated = bool(
        re.search(r"\b(no|without|ruled out|rule out|negative for)\b.{0,35}\bpneumonia\b", t)
    )
    mentioned = bool(re.search(r"\bpneumonia\b", t))
    return 1 if (mentioned and not negated) else 0


def fuse_scores(
    rule_pred: int,
    vision_prob: float = VISION_PROB,
    text_weight: float = TEXT_WEIGHT,
) -> int:
    vision_weight = 1.0 - text_weight
    score = (text_weight * float(rule_pred)) + (vision_weight * float(vision_prob))
    return 1 if score >= 0.5 else 0


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float | int]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    total = max(len(y_true), 1)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
    }


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV nahi mili: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    text_col = pick_text_column(df)
    label_col = pick_label_column(df)
    if label_col is None or text_col is None:
        raise ValueError(f"Label ya text column nahi mila. Columns: {list(df.columns)}")

    y_true = [1 if float(v) >= 0.5 else 0 for v in df[label_col]]
    texts = [v if pd.notna(v) else "" for v in df[text_col]]
    rule_preds = [predict_pneumonia_rule(t) for t in texts]
    fused_preds = [
        fuse_scores(r, vision_prob=VISION_PROB, text_weight=TEXT_WEIGHT)
        for r in rule_preds
    ]

    print("Fused rows:", len(df))
    print(f"Using VISION_PROB={VISION_PROB}, TEXT_WEIGHT={TEXT_WEIGHT}")
    print("Fused baseline metrics:", compute_metrics(y_true, fused_preds))


if __name__ == "__main__":
    main()