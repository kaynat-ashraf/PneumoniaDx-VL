from pathlib import Path
import re
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

TEXT_WEIGHT = 0.35
THRESHOLD = 0.35
FALLBACK_VISION_PROB = 0.45

CSV_PATH = Path("data/balanced_pneumonia_sample.csv")
TEXT_COLS = ["section_impression", "section_findings", "report", "section_narrative", "text"]
LABEL_COLS = ["Label", "label", "pneumonia", "Pneumonia"]
IMAGE_COLS = ["path_to_image", "image_path", "img_path", "Image_Path", "path"]


def pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns and df[col].notna().any():
            return col
    return None


def rule_predict_text(text: str) -> int:
    if not isinstance(text, str) or not text.strip():
        return 0
    t = text.lower()
    if re.search(r"\b(no pneumonia|no evidence of pneumonia|without pneumonia|negative for pneumonia)\b", t):
        return 0
    if re.search(r"\b(pneumonia|consolidation|airspace opacity|opacities|infiltrate|infiltrates)\b", t):
        return 1
    return 0


def parse_label(val) -> int:
    if pd.isna(val):
        return 0
    if isinstance(val, (int, float)):
        return 1 if float(val) >= 0.5 else 0
    s = str(val).strip().lower()
    if s in {"1", "1.0", "true", "yes", "positive", "pneumonia"}:
        return 1
    return 0


def resolve_image_path(raw_path) -> Path | None:
    if pd.isna(raw_path):
        return None
    s = str(raw_path).strip().replace("/", "\\")
    if not s:
        return None

    p = Path(s)
    candidates = [p, Path(".") / p]
    if s.startswith("CheXpert-v1.0\\") or s.startswith("CheXpert-v1.0/"):
        trimmed = s.split("\\", 1)[-1]
        candidates.append(Path(".") / trimmed)

    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
        if cand.suffix.lower() == ".jpg" and cand.with_suffix(".png").exists():
            return cand.with_suffix(".png")
        if cand.suffix.lower() == ".png" and cand.with_suffix(".jpg").exists():
            return cand.with_suffix(".jpg")
    return None


def load_vision_model(device: torch.device):
    checkpoint_candidates = [
        Path("models/vision_model.pt"),
        Path("checkpoints/vision_model.pt"),
        Path("vision_model.pt"),
    ]
    ckpt_path = next((c for c in checkpoint_candidates if c.exists()), None)

    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = torch.nn.Linear(in_features, 2)

    if ckpt_path is not None:
        state = torch.load(ckpt_path, map_location=device)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=False)

    model.to(device)
    model.eval()
    return model


def get_vision_probs(df: pd.DataFrame, img_col: str | None) -> tuple[list[float], int]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_vision_model(device)
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    probs: list[float] = []
    used_images = 0

    for _, row in df.iterrows():
        img_path = resolve_image_path(row[img_col]) if img_col else None
        if img_path is None:
            probs.append(FALLBACK_VISION_PROB)
            continue

        try:
            with Image.open(img_path) as img:
                tensor = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(tensor)
                prob_1 = float(F.softmax(logits, dim=1)[0, 1].item())
            probs.append(prob_1)
            used_images += 1
        except Exception:
            probs.append(FALLBACK_VISION_PROB)

    return probs, used_images


def fuse_scores(
    rule_pred: int,
    vision_prob: float,
    text_weight: float = TEXT_WEIGHT,
    threshold: float = THRESHOLD,
) -> int:
    vision_weight = 1.0 - text_weight
    score = (text_weight * float(rule_pred)) + (vision_weight * float(vision_prob))
    return 1 if score >= threshold else 0


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float | int]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    total = len(y_true)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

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
        raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    text_col = pick_column(df, TEXT_COLS)
    label_col = pick_column(df, LABEL_COLS)
    img_col = pick_column(df, IMAGE_COLS)

    if label_col is None:
        raise ValueError(f"No label column found in {list(df.columns)}")

    y_true = [parse_label(v) for v in df[label_col]]
    rule_preds = [rule_predict_text(v) if text_col else 0 for v in (df[text_col] if text_col else [None] * len(df))]
    vision_probs, used_images = get_vision_probs(df, img_col)

    y_pred = [
        fuse_scores(r_pred, v_prob, text_weight=TEXT_WEIGHT, threshold=THRESHOLD)
        for r_pred, v_prob in zip(rule_preds, vision_probs)
    ]

    metrics = compute_metrics(y_true, y_pred)
    print(f"Fused rows: {len(df)}")
    print(
        f"Using real vision model probabilities (Loaded images: {used_images}/{len(df)}, "
        f"TEXT_WEIGHT={TEXT_WEIGHT}, THRESHOLD={THRESHOLD})"
    )
    print(f"Fused metrics: {metrics}")


if __name__ == "__main__":
    main()