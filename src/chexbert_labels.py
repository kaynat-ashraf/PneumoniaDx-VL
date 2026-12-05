from pathlib import Path
import re
import pandas as pd

CSV_PATH = Path("data/balanced_pneumonia_sample.csv")
TEXT_COLS = ["section_impression", "section_findings", "report", "section_narrative"]


def pick_text_column(df: pd.DataFrame) -> str | None:
    for col in TEXT_COLS:
        if col in df.columns and df[col].notna().any():
            return col
    return None


def pick_label_column(df: pd.DataFrame) -> str | None:
    for col in ["Label", "label", "pneumonia", "Pneumonia"]:
        if col in df.columns:
            return col
    return None


def extract_rule_labels(text: str) -> dict[str, int]:
    t = str(text).lower()
    negated_pneumonia = bool(
        re.search(r"\b(no|without|ruled out|rule out|negative for)\b.{0,35}\bpneumonia\b", t)
    )
    mentions_pneumonia = bool(re.search(r"\bpneumonia\b", t))
    pneumonia_flag = 1 if (mentions_pneumonia and not negated_pneumonia) else 0

    return {
        "pred_pneumonia": pneumonia_flag,
        "has_consolidation": int("consolidation" in t),
        "has_opacity_infiltrate": int(any(k in t for k in ["opacity", "opacities", "infiltrate", "air space"])),
        "has_effusion": int("effusion" in t),
    }


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV nahi mili: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    text_col = pick_text_column(df)
    label_col = pick_label_column(df)

    print("Total rows:", len(df))
    print("Text column:", text_col)
    print("Label column:", label_col)

    if label_col:
        print("Ground-truth Label counts:")
        print(df[label_col].value_counts(dropna=False).to_dict())

    if text_col:
        records = [extract_rule_labels(val if pd.notna(val) else "") for val in df[text_col]]
        pred_df = pd.DataFrame(records)
        print("Rule-based label counts:")
        print(pred_df.sum().to_dict())
        for i in range(min(3, len(df))):
            gt = df.iloc[i][label_col] if label_col else "N/A"
            print(f"Row {i + 1} -> GT={gt}, Pred={records[i]}")


if __name__ == "__main__":
    main()