from pathlib import Path
import pandas as pd

CSV_PATH = Path("data/balanced_pneumonia_sample.csv")
CANDIDATE_COLS = ["report", "section_impression", "section_findings", "section_narrative"]


def pick_report_column(df: pd.DataFrame) -> str | None:
    for col in CANDIDATE_COLS:
        if col in df.columns and df[col].notna().any():
            return col
    return None


def build_summary(row: pd.Series, col: str | None) -> str:
    if col and pd.notna(row.get(col)):
        text = " ".join(str(row[col]).split())
        return text[:220] + ("..." if len(text) > 220 else "")
    return "No report text available."


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV nahi mili: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    rep_col = pick_report_column(df)
    print("Total rows:", len(df))
    print("Selected report column:", rep_col)

    for i in range(min(3, len(df))):
        row = df.iloc[i]
        label = row["Label"] if "Label" in df.columns else row.get("label", "N/A")
        print(f"\n--- Sample {i + 1} (Label={label}) ---")
        print(build_summary(row, rep_col))


if __name__ == "__main__":
    main()