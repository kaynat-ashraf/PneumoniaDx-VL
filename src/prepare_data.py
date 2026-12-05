import os
import pandas as pd


def create_balanced_sample(
    csv_path: str = r"data\df_chexpert_plus_240401.csv",
    images_root: str = r"data\sample_images",
    out_csv: str = r"data\balanced_pneumonia_sample.csv",
    samples_per_class: int = 200,
    random_state: int = 42,
) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    target_col = None
    for candidate in ["Pneumonia", "pneumonia", "pneumonia_label"]:
        if candidate in df.columns:
            target_col = candidate
            break

    if target_col is not None:
        labels = pd.to_numeric(df[target_col], errors="coerce")
        df = df.copy()
        df["label"] = labels.replace(-1, 0)
        df = df[df["label"].isin([0, 1])]
    else:
        text_cols = [
            c
            for c in [
                "section_impression",
                "section_findings",
                "section_summary",
                "report",
            ]
            if c in df.columns
        ]
        if not text_cols:
            raise ValueError(
                f"No pneumonia label or report text column found. Available columns: {list(df.columns)}"
            )

        combined_text = df[text_cols].fillna("").agg(" ".join, axis=1).str.lower()
        has_pneumonia = combined_text.str.contains(r"\bpneumonia\b", regex=True)
        no_pneumonia = combined_text.str.contains(
            r"\b(?:no|without|clear of|free of|negative for)\s+(?:acute\s+)?pneumonia\b",
            regex=True,
        )

        df = df.copy()
        df.loc[has_pneumonia & ~no_pneumonia, "label"] = 1
        df.loc[
            no_pneumonia | (~has_pneumonia & combined_text.str.strip().ne("")),
            "label",
        ] = 0
        df = df[df["label"].isin([0, 1])]

    path_col = None
    for candidate in ["path_to_image", "image_path", "Path", "path"]:
        if candidate in df.columns:
            path_col = candidate
            break

    if path_col is not None and os.path.isdir(images_root):
        local_files = {}
        for root, _, files in os.walk(images_root):
            for fname in files:
                local_files[fname.lower()] = os.path.join(root, fname)

        def resolve_local_image(raw_path):
            if not isinstance(raw_path, str) or not raw_path.strip():
                return None
            fname = os.path.basename(raw_path.strip()).lower()
            return local_files.get(fname)

        df["local_image_path"] = df[path_col].apply(resolve_local_image)
        matched_df = df[df["local_image_path"].notna()]
        if len(matched_df) >= 2:
            df = matched_df

    pos_df = df[df["label"] == 1]
    neg_df = df[df["label"] == 0]

    n_pos = min(samples_per_class, len(pos_df))
    n_neg = min(samples_per_class, len(neg_df))

    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"Insufficient samples for balance: positive={len(pos_df)}, negative={len(neg_df)}"
        )

    pos_sample = pos_df.sample(n=n_pos, random_state=random_state)
    neg_sample = neg_df.sample(n=n_neg, random_state=random_state)

    final_df = (
        pd.concat([pos_sample, neg_sample], ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )

    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    final_df.to_csv(out_csv, index=False)
    print(
        f"Saved {len(final_df)} balanced records (pos={n_pos}, neg={n_neg}) to {out_csv}"
    )
    return final_df


if __name__ == "__main__":
    create_balanced_sample()