import os
import pandas as pd
from PIL import Image

def create_balanced_sample(csv_path, images_root, output_dir="data/sample_images", out_csv="data/balanced_subset.csv", samples_per_class=250):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    if "Pneumonia" not in df.columns:
        raise ValueError("Expected 'Pneumonia' label column in CheXpert Plus metadata CSV.")
    pos_df = df[df["Pneumonia"] == 1.0].dropna(subset=["path_to_image"])
    neg_df = df[df["Pneumonia"] != 1.0].dropna(subset=["path_to_image"])
    n_pos = min(len(pos_df), samples_per_class)
    n_neg = min(len(neg_df), samples_per_class)
    balanced_df = pd.concat([pos_df.sample(n=n_pos, random_state=42), neg_df.sample(n=n_neg, random_state=42)]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    valid_rows = []
    for _, row in balanced_df.iterrows():
        img_path = os.path.join(images_root, str(row["path_to_image"]))
        if os.path.exists(img_path):
            try:
                with Image.open(img_path) as im:
                    im.verify()
                valid_rows.append(row)
            except Exception:
                continue
    final_df = pd.DataFrame(valid_rows)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    final_df.to_csv(out_csv, index=False)
    print(f"Saved {len(final_df)} verified balanced records to {out_csv}")

if __name__ == "__main__":
    print("prepare_data.py ready. Pass CheXpert Plus CSV path and images folder when running.")
if __name__ == "__main__"
    print("prepare_data.py ready. Pass CheXpert Plus CSV path and images folder when running.")
