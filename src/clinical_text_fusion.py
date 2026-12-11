"""
clinical_text_fusion.py
Baseline multimodal fusion for PneumoniaDx-VL (FYP-I).

Pipeline:
    clinical text -> rule-based symptom features -> text score (0..1)
    fused_prob = (1 - TEXT_WEIGHT) * vision_prob + TEXT_WEIGHT * text_score
    prediction = "Pneumonia" if fused_prob >= THRESHOLD else "No Pneumonia"

NOTE: This is a rule-based baseline, NOT a trained language model.
Symptom weights are heuristic (not learned). Llama-3 + LoRA and
cross-attention are planned for FYP-II.
"""

import math
import re

__all__ = ["fuse", "extract_text_features", "text_score",
           "TEXT_WEIGHT", "THRESHOLD"]

TEXT_WEIGHT = 0.35
THRESHOLD = 0.35

# symptom -> (regex patterns, weight). Weights are heuristic, not learned.
SYMPTOMS = {
    "fever": ([r"\bfever\b", r"\bfebrile\b", r"\bpyrexia\b"], 0.20),
    "cough": ([r"\bcough(ing)?\b"], 0.20),
    "sputum": ([r"\bsputum\b", r"\bphlegm\b", r"\bproductive\b"], 0.15),
    "dyspnea": ([r"shortness of breath", r"\bdyspn(o)?ea\b",
                 r"\bbreathless(ness)?\b"], 0.20),
    "chest_pain": ([r"chest pain", r"pleuritic"], 0.10),
    "chills": ([r"\bchills\b", r"\brigors?\b"], 0.05),
    "hypoxia": ([r"\bhypox(ia|emia)\b", r"low oxygen",
                 r"spo2\s*(<|below)\s*9\d"], 0.10),
}

# Negation handling: a negation cue within the last few words of the same
# clause (before the symptom) negates it.
NEGATION_RE = re.compile(
    r"\b(no|denies|denied|denying|without|not|negative for|"
    r"absence of|free of|ruled out)\b"
)
CLAUSE_SPLIT_RE = re.compile(r"[.!?;:\n]")
CONTRAST_RE = re.compile(r"\b(but|however|although|though|except)\b")
NEGATION_WINDOW = 4  # words


def _is_negated(text, match_start):
    """True if the symptom starting at match_start is negated.

    Looks only at the same clause (stops at . ! ? ; : and at words like
    'but'/'however'), then checks the last few words for a negation cue.
    Heuristic: it cannot handle every sentence structure.
    """
    clause = CLAUSE_SPLIT_RE.split(text[:match_start])[-1]
    parts = CONTRAST_RE.split(clause)
    clause = parts[-1]  # text after the last contrast word
    window = " ".join(clause.split()[-NEGATION_WINDOW:])
    return NEGATION_RE.search(window) is not None


def extract_text_features(text):
    """Return dict symptom -> 1 (present) / 0 (absent, negated or no text)."""
    features = {name: 0 for name in SYMPTOMS}
    if not isinstance(text, str) or not text.strip():
        return features
    text = " ".join(text.lower().split())  # lowercase, collapse whitespace
    for name, (patterns, _) in SYMPTOMS.items():
        for pat in patterns:
            for m in re.finditer(pat, text):
                if not _is_negated(text, m.start()):
                    features[name] = 1
                    break
            if features[name]:
                break
    return features


def text_score(features):
    """Weighted sum of present symptoms, capped to [0, 1]."""
    score = sum(SYMPTOMS[k][1] for k, v in features.items() if v)
    return min(1.0, score)


def _check_unit(value, name):
    """Validate a probability/weight/threshold: a number in [0, 1]."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} is missing or invalid: {value!r}")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if math.isnan(value):
        raise ValueError(f"{name} is NaN")
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be between 0.0 and 1.0, got {value}")
    return value


def fuse(vision_prob, clinical_text=None,
         text_weight=TEXT_WEIGHT, threshold=THRESHOLD):
    """
    Combine the DenseNet-121 pneumonia probability with clinical text.

    If no usable text is given, falls back to the vision probability only.
    Raises ValueError for invalid probabilities, weights or thresholds.
    """
    vision_prob = _check_unit(vision_prob, "vision_prob")
    text_weight = _check_unit(text_weight, "text_weight")
    threshold = _check_unit(threshold, "threshold")

    features = extract_text_features(clinical_text)
    has_text = isinstance(clinical_text, str) and clinical_text.strip() != ""

    if has_text:
        t_score = text_score(features)
        fused = (1.0 - text_weight) * vision_prob + text_weight * t_score
        mode = "multimodal"
    else:
        t_score = None
        fused = vision_prob
        mode = "vision_only (no clinical text)"

    fused_rounded = round(fused, 4)
    pred_label = "Pneumonia" if fused >= threshold else "No Pneumonia"

    return {
        "vision_prob": round(vision_prob, 4),
        "text_score": None if t_score is None else round(t_score, 4),
        "fused_prob": fused_rounded,
        "probability": fused_rounded,   # alias for other modules (API/UI)
        "prediction": pred_label,
        "label": pred_label,            # alias for other modules (API/UI)
        "mode": mode,
        "symptoms_found": [k for k, v in features.items() if v],
    }


if __name__ == "__main__":
    # Self-checks. Run: python clinical_text_fusion.py
    r = fuse(0.30, "Patient has fever and productive cough, shortness of breath")
    assert r["symptoms_found"] == ["fever", "cough", "sputum", "dyspnea"], r
    assert r["fused_prob"] == 0.4575 and r["prediction"] == "Pneumonia", r

    assert fuse(0.30, "Denies fever, no cough")["symptoms_found"] == []
    assert fuse(0.30, "negative for fever")["symptoms_found"] == []

    r = fuse(0.30, "No chest pain. Fever and cough present.")
    assert r["symptoms_found"] == ["fever", "cough"], r

    r = fuse(0.30, "no fever but cough")
    assert r["symptoms_found"] == ["cough"], r

    for empty in ("", "   ", None):
        r = fuse(0.30, empty)
        assert r["mode"].startswith("vision_only") and r["fused_prob"] == 0.3

    for bad in (float("nan"), None, 1.5, -0.1, "abc"):
        try:
            fuse(bad, "fever")
            raise SystemExit(f"FAIL: accepted vision_prob={bad!r}")
        except ValueError:
            pass
    try:
        fuse(0.3, "fever", text_weight=1.2)
        raise SystemExit("FAIL: accepted text_weight=1.2")
    except ValueError:
        pass

    print("All checks passed.")
    print(fuse(0.30, "Patient has fever and productive cough, shortness of breath"))
