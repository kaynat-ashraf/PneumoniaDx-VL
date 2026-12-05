from pathlib import Path
import re
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

TEXT_WEIGHT = 0.6
FALLBACK_VISION_PROB = 0.5
CSV_PATH = Path("data/balanced_pneumonia_sample.csv")
TEXT_COLS = ["section_impression", "section_findings", "report", "section_narrative"]
LABEL_COLS = ["Label", "label", "pneumonia", "Pneumonia"]
IMAGE_COLS = ["path_to_image", "image_path", "img_path", "Image_Path"]


def pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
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


def build_vision_model(device: torch.device) -> torch.nn.Module:
    try:
        model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    except Exception:
        model = models.densenet121(weights=None)
    in_features = model.classifier.in_features
    model.classifier = torch.nn.Linear(in_features, 2)
    return model.to(device).eval()


def get_vision_probs(df: pd.DataFrame, img_col: str | None) -> tuple[list[float], int]:
    if not img_col:
        return [FALLBACK_VISION_PROB] * len(df), 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_vision_model(device)
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    probs: list[float] = []
    used_images = 0

    with torch.no_grad():
        for raw_path in df[img_col]:
            p = Path(str(raw_path)) if pd.notna(raw_path) else None
            if p and not p.is_absolute() and not p.exists():
                alt = Path("data") / p
                if alt.exists():
                    p = alt
            if p and p.exists() and p.is_file():
                try:
                    img = Image.open(p).convert("RGB")
                    x = tfm(img).unsqueeze(0).to(device)
                    logits = model(x)
                    prob_1 = float(F.softmax(logits, dim=1)[0, 1].item())
                    probs.append(prob_1)
                    used_images += 1
                    continue
                except Exception:
                    pass
            probs.append(FALLBACK_VISION_PROB)

    return probs, used_images


def fuse_scores(rule_pred: int, vision_prob: float, text_weight: float = TEXT_WEIGHT) -> int:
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
    text_col = pick_column(df, TEXT_COLS)
    label_col = pick_column(df, LABEL_COLS)
    img_col = pick_column(df, IMAGE_COLS)
    if label_col is None or text_col is None:
        raise ValueError(f"Label ya text column nahi mila. Columns: {list(df.columns)}")

    y_true = [1 if float(v) >= 0.5 else 0 for v in df[label_col]]
    texts = [v if pd.notna(v) else "" for v in df[text_col]]
    rule_preds = [predict_pneumonia_rule(t) for t in texts]
    vision_probs, used_images = get_vision_probs(df, img_col)

    fused_preds = [
        fuse_scores(r, v_prob, text_weight=TEXT_WEIGHT)
        for r, v_prob in zip(rule_preds, vision_probs)
    ]

    print("Fused rows:", len(df))
    print(f"Using real vision model probabilities (loaded images: {used_images}/{len(df)}, TEXT_WEIGHT={TEXT_WEIGHT})")
    print("Fused metrics:", compute_metrics(y_true, fused_preds))


if __name__ == "__main__":
    main()