"""
report_ui_app.py
Streamlit UI and CLI report generator for PneumoniaDx-VL (FYP-I).

Run the web UI :  streamlit run src/report_ui_app.py
Run the CLI    :  python src/report_ui_app.py --image xray.png --text "fever, cough"

What it does
    X-ray  -> DenseNet-121 pneumonia score -> Grad-CAM overlay
    clinical text -> rule-based symptom score (clinical_text_fusion.py)
    both  -> baseline weighted fusion -> editable report draft (TXT / PDF / JSON)

Design rules
    * No trained checkpoint = no prediction. The old brightness-based fallback
      produced fake "probabilities", so it now runs only in an explicit,
      clearly labelled DEMO mode.
    * Fusion problems are reported, never silently replaced by a stand-in.
    * This is a research prototype, not a medical device.
"""

import argparse
import hashlib
import io
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import streamlit as st
except ImportError:
    st = None

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
for _p in (str(CURRENT_DIR), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# --- Munaza's baseline clinical text fusion (fails loudly, no silent stand-in)
try:
    from clinical_text_fusion import THRESHOLD, TEXT_WEIGHT, fuse as fusion_fuse
    FUSION_ERROR = None
except Exception as _exc:  # noqa: BLE001
    THRESHOLD, TEXT_WEIGHT = 0.35, 0.35
    fusion_fuse = None
    FUSION_ERROR = f"{type(_exc).__name__}: {_exc}"

# --- Optional PyTorch / torchvision
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models
except Exception:  # noqa: BLE001
    torch = nn = F = models = None

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
MAX_UPLOAD_MB = 25
MAX_SIDE = 2048          # larger images are downscaled (memory / speed)
MIN_SIDE = 64            # smaller images are rejected
Image.MAX_IMAGE_PIXELS = 60_000_000   # decompression-bomb guard

# Index of the Pneumonia output in the checkpoint. MUST match train_vision.py.
PNEUMONIA_INDEX = int(os.environ.get("PNEUMONIADX_PNEUMONIA_INDEX", "0"))
INPUT_SIZE = 224
# Must match the transforms used in training (see vision_model.py / train_vision.py).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
GRADCAM_TARGET_SECONDS = 2.0   # proposal target

DISCLAIMER = (
    "Research use only: This FYP-I prototype is for academic and research purposes only. "
    "It is not a medical device and must not be used for clinical diagnosis or "
    "treatment decisions."
)

RESULT_TEXT = {
    "Pneumonia": "Suggestive of pneumonia",
    "No Pneumonia": "Not suggestive of pneumonia",
}


class ModelNotAvailableError(RuntimeError):
    """Raised when a prediction is requested but no trained model is loaded."""


# --------------------------------------------------------------------------
# Image loading and checks
# --------------------------------------------------------------------------
def load_image_from_bytes(raw_bytes):
    """Validate and decode bytes into an RGB uint8 array (H, W, 3).

    Raises ValueError with a user-friendly message for empty, oversized,
    corrupt, non-image or tiny files. Very large images are downscaled.
    """
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    size_mb = len(raw_bytes) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        raise ValueError(f"File size ({size_mb:.1f} MB) exceeds the limit of {MAX_UPLOAD_MB} MB.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()  # force full decode so truncated files fail here
            img = ImageOps.exif_transpose(img)
            if img.mode.startswith("I") or img.mode == "F":  # 16-bit / float X-rays
                arr = np.asarray(img, dtype=np.float32)
                lo, hi = float(arr.min()), float(arr.max())
                arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
                img = Image.fromarray(arr.astype(np.uint8))
            img = img.convert("RGB")
            if max(img.size) > MAX_SIDE:
                img.thumbnail((MAX_SIDE, MAX_SIDE))
            rgb = np.asarray(img, dtype=np.uint8)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("Invalid or unreadable image. Please upload a valid PNG, JPG or JPEG file.") from exc

    if min(rgb.shape[:2]) < MIN_SIDE:
        raise ValueError(f"Image is too small ({rgb.shape[1]}x{rgb.shape[0]}). Minimum is {MIN_SIDE}x{MIN_SIDE}.")
    return rgb


def image_quality_warnings(rgb):
    """Cheap sanity checks; returns a list of human-readable warnings."""
    warns = []
    h, w = rgb.shape[:2]
    if min(h, w) < INPUT_SIZE:
        warns.append(f"Low resolution ({w}x{h}); results may be unreliable.")
    f = rgb.astype(np.float32)
    chroma = float(np.mean(np.abs(f[..., 0] - f[..., 1]) + np.abs(f[..., 1] - f[..., 2]))) / 2.0
    if chroma > 12.0:
        warns.append("Image is strongly coloured. Chest X-rays are normally grayscale; "
                     "please check that this is a chest X-ray.")
    if float((f.mean(axis=2) / 255.0).std()) < 0.05:
        warns.append("Very low contrast image.")
    return warns


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
def _find_checkpoint():
    """Locate the trained checkpoint (env var first, then models/ and checkpoints/)."""
    env = os.environ.get("PNEUMONIADX_CHECKPOINT")
    if env:
        p = Path(env)
        return p if p.is_file() else None
    for name in ("models/densenet121_chexpert.pth", "checkpoints/best_model.pth",
                 "checkpoints/densenet121.pth"):
        p = PROJECT_ROOT / name
        if p.is_file():
            return p
    found = []
    for folder in ("models", "checkpoints"):
        d = PROJECT_ROOT / folder
        if d.is_dir():
            found += list(d.glob("*.pth"))
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def _torch_load(path):
    try:  # weights_only avoids executing arbitrary pickled code
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:  # very old torch without weights_only
        return torch.load(str(path), map_location="cpu")


def load_vision_model_ex():
    """Load DenseNet-121. Returns (model_or_None, checkpoint_path_or_None, message)."""
    if torch is None or models is None:
        return None, None, "PyTorch/torchvision is not installed."
    ckpt = _find_checkpoint()
    if ckpt is None:
        return None, None, ("No trained checkpoint found. Put it at models/densenet121_chexpert.pth "
                            "or set PNEUMONIADX_CHECKPOINT.")
    try:
        state = _torch_load(ckpt)
        if isinstance(state, dict):
            state = state.get("state_dict") or state.get("model_state_dict") or state
        cleaned = {k.replace("module.", "", 1): v for k, v in state.items()}
        weight = cleaned.get("classifier.weight")
        if weight is None:
            return None, ckpt, "Checkpoint has no 'classifier.weight'; it does not look like a torchvision DenseNet-121."
        model = models.densenet121(weights=None)  # never downloads ImageNet weights
        model.classifier = nn.Linear(model.classifier.in_features, int(weight.shape[0]))
        result = model.load_state_dict(cleaned, strict=False)
        if result.missing_keys:
            return None, ckpt, (f"Checkpoint does not match DenseNet-121 "
                                f"({len(result.missing_keys)} missing keys, e.g. {result.missing_keys[0]}).")
        n_out = int(weight.shape[0])
        if PNEUMONIA_INDEX >= n_out:
            return None, ckpt, f"PNEUMONIA_INDEX={PNEUMONIA_INDEX} but the model has only {n_out} output(s)."
        model.eval()
        extra = f", {len(result.unexpected_keys)} unexpected keys ignored" if result.unexpected_keys else ""
        return model, ckpt, f"Loaded {ckpt.name} ({n_out} output(s), Pneumonia index {PNEUMONIA_INDEX}{extra})."
    except Exception as exc:  # noqa: BLE001
        return None, ckpt, f"Could not load checkpoint: {type(exc).__name__}: {exc}"


def load_vision_model():
    """Backward-compatible wrapper: returns (model, checkpoint_path)."""
    model, ckpt, _ = load_vision_model_ex()
    return model, ckpt


# --------------------------------------------------------------------------
# Prediction and Grad-CAM
# --------------------------------------------------------------------------
def _to_tensor(rgb):
    img = Image.fromarray(rgb).resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).float()


def _demo_prob(rgb):
    """Brightness heuristic. NOT a medical model; used only in explicit DEMO mode."""
    gray = np.mean(rgb.astype(np.float32), axis=2) / 255.0
    raw = 0.25 + 0.45 * float(gray.mean()) + 0.30 * min(1.0, float(gray.std()) * 2.0)
    return float(np.clip(raw, 0.05, 0.95))


def predict_vision_prob(rgb_array, model=None, allow_demo=False):
    """Return (pneumonia_probability, source). Raises ModelNotAvailableError without a model."""
    if (rgb_array is None or not isinstance(rgb_array, np.ndarray)
            or rgb_array.ndim != 3 or rgb_array.shape[2] != 3):
        raise ValueError("Expected RGB image array with shape (H, W, 3).")
    if model is None or torch is None:
        if allow_demo:
            return _demo_prob(rgb_array), "demo_heuristic (NOT a trained model)"
        raise ModelNotAvailableError(
            "No trained DenseNet-121 model is loaded, so no prediction can be made.")
    with torch.no_grad():
        logits = model(_to_tensor(rgb_array))
        prob = float(torch.sigmoid(logits[0, PNEUMONIA_INDEX]).item())
    return float(np.clip(prob, 0.0, 1.0)), "densenet121"


def _jet(x):
    """Numpy JET colormap (0..1 -> RGB 0..255); avoids needing OpenCV."""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], axis=-1) * 255.0


def overlay_cam(rgb, cam, alpha=0.4):
    """Blend a CAM (any 2-D float array) onto the RGB image. Returns None if CAM is flat."""
    cam = np.asarray(cam, dtype=np.float32)
    span = float(cam.max() - cam.min())
    if span < 1e-8:
        return None
    cam = (cam - cam.min()) / span
    if cam.shape != rgb.shape[:2]:
        cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (rgb.shape[1], rgb.shape[0]), Image.BILINEAR), dtype=np.float32) / 255.0
    blended = (1.0 - alpha) * rgb.astype(np.float32) + alpha * _jet(cam)
    return np.uint8(np.clip(blended, 0, 255))


def compute_gradcam_overlay(rgb_array, model=None, alpha=0.4):
    """Grad-CAM overlay for the Pneumonia output, or None if unavailable.

    Uses autograd.grad on the last feature map instead of backward hooks:
    DenseNet applies an in-place ReLU after `features`, which breaks hooks.
    """
    if model is None or torch is None or not hasattr(model, "features"):
        return None
    try:
        x = _to_tensor(rgb_array).requires_grad_(True)
        with torch.enable_grad():
            feats = model.features(x)                                   # (1, C, 7, 7)
            pooled = F.adaptive_avg_pool2d(F.relu(feats), (1, 1)).flatten(1)
            score = model.classifier(pooled)[0, PNEUMONIA_INDEX]
            grads = torch.autograd.grad(score, feats)[0]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * feats).sum(dim=1, keepdim=True)).detach()
        return overlay_cam(rgb_array, cam[0, 0].cpu().numpy(), alpha)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------
# Analysis, fusion and report
# --------------------------------------------------------------------------
def analyze_image(rgb_array, model=None, allow_demo=False):
    """Vision-only part (the slow one): probability, Grad-CAM, timings, warnings."""
    t0 = time.perf_counter()
    prob, source = predict_vision_prob(rgb_array, model=model, allow_demo=allow_demo)
    t_inf = time.perf_counter() - t0
    t0 = time.perf_counter()
    heatmap = compute_gradcam_overlay(rgb_array, model=model)
    t_cam = time.perf_counter() - t0
    return {
        "vision_prob": float(prob),
        "vision_mode": source,
        "demo_mode": source.startswith("demo"),
        "heatmap": heatmap,
        "inference_s": round(t_inf, 3),
        "gradcam_s": round(t_cam, 3) if heatmap is not None else None,
        "warnings": image_quality_warnings(rgb_array),
    }


def _verification(has_text, symptoms, vision_label, fused_label):
    if not has_text:
        return "No clinical text provided: result is based on the X-ray only."
    if vision_label != fused_label:
        return (f"Clinical text changed the decision (X-ray only: {RESULT_TEXT[vision_label].lower()}; "
                f"after fusion: {RESULT_TEXT[fused_label].lower()}). Review carefully.")
    if not symptoms:
        return "No pneumonia-related symptoms were detected in the text."
    return "X-ray and clinical text are consistent."


def fuse_report(analysis, clinical_text, ckpt_path=None):
    """Combine the image analysis with clinical text into the final report dict."""
    if fusion_fuse is None:
        raise RuntimeError(f"clinical_text_fusion.py could not be imported ({FUSION_ERROR}).")
    fr = fusion_fuse(vision_prob=analysis["vision_prob"], clinical_text=clinical_text,
                     text_weight=TEXT_WEIGHT, threshold=THRESHOLD)
    vision_label = "Pneumonia" if analysis["vision_prob"] >= THRESHOLD else "No Pneumonia"
    has_text = isinstance(clinical_text, str) and clinical_text.strip() != ""
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "clinical_text": (clinical_text or "").strip(),
        "vision_prob": fr["vision_prob"],
        "vision_mode": analysis["vision_mode"],
        "demo_mode": analysis["demo_mode"],
        "checkpoint": str(ckpt_path) if ckpt_path else "none",
        "text_score": fr["text_score"],
        "fused_prob": fr["fused_prob"],
        "prediction": fr["prediction"],
        "fusion_mode": fr["mode"],
        "symptoms_found": fr["symptoms_found"],
        "verification": _verification(has_text, fr["symptoms_found"], vision_label, fr["prediction"]),
        "inference_s": analysis["inference_s"],
        "gradcam_s": analysis["gradcam_s"],
        "warnings": analysis["warnings"],
        "heatmap": analysis["heatmap"],
    }


def build_report(rgb_array, clinical_text, model=None, ckpt_path=None, allow_demo=False):
    """One-call helper (kept for the API / CLI): analysis + fusion."""
    return fuse_report(analyze_image(rgb_array, model=model, allow_demo=allow_demo),
                       clinical_text, ckpt_path=ckpt_path)


def result_phrase(report):
    if report["demo_mode"]:
        return "DEMO MODE - not a valid result"
    return RESULT_TEXT.get(report["prediction"], report["prediction"])


def format_report_text(report):
    """Plain-text report draft (also the starting text of the editable draft in the UI)."""
    fmt = lambda v: "N/A" if v is None else f"{v:.4f}"  # noqa: E731
    cam = ("not available" if report["gradcam_s"] is None else
           f"generated in {report['gradcam_s']:.2f} s (target < {GRADCAM_TARGET_SECONDS:.0f} s)")
    lines = [
        "PNEUMONIADX-VL - AI-ASSISTED DRAFT REPORT",
        f"Generated: {report['timestamp']}",
        "RESEARCH PROTOTYPE - NOT FOR CLINICAL USE",
        "",
        "CLINICAL INFORMATION",
        f"Symptoms / history (as entered): {report['clinical_text'] or 'Not provided'}",
        "Symptoms detected: " + (", ".join(report["symptoms_found"]) or "none"),
        "",
        "AI FINDINGS (baseline multimodal fusion)",
        f"X-ray score: {fmt(report['vision_prob'])}   [source: {report['vision_mode']}]",
        f"Clinical text score (rule-based): {fmt(report['text_score'])}",
        f"Fused score: {fmt(report['fused_prob'])}   (text weight {TEXT_WEIGHT}, threshold {THRESHOLD})",
        f"Result: {result_phrase(report)}",
        f"Verification: {report['verification']}",
        f"Grad-CAM: {cam}",
    ]
    if report["warnings"]:
        lines += ["", "IMAGE WARNINGS"] + [f"- {w}" for w in report["warnings"]]
    lines += [
        "", "NOTES AND LIMITATIONS",
        "- Scores are model outputs, not calibrated clinical probabilities.",
        "- Clinical text is analysed with simple rules, not a trained language model.",
        "- This draft must be reviewed and edited by a qualified radiologist.",
        "", DISCLAIMER,
    ]
    return "\n".join(lines)


def build_pdf(report, rgb=None, draft_text=None):
    """PDF bytes via ReportLab (images + the draft text), or None if ReportLab is missing."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import Image as RLImage
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError:
        return None

    styles = getSampleStyleSheet()
    story = [Paragraph("PneumoniaDx-VL - AI-assisted draft report", styles["Title"]),
             Paragraph(escape(DISCLAIMER), styles["Italic"]), Spacer(1, 0.4 * cm)]

    def as_image(arr, caption):
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        buf.seek(0)
        h, w = arr.shape[:2]
        width = 7.5 * cm
        return [RLImage(buf, width=width, height=width * h / w), Paragraph(escape(caption), styles["BodyText"])]

    cells = []
    if rgb is not None:
        cells.append(as_image(rgb, "Uploaded X-ray"))
    if report.get("heatmap") is not None:
        cells.append(as_image(report["heatmap"], "Grad-CAM overlay"))
    if cells:
        table = Table([cells])
        table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("BOX", (0, 0), (-1, -1), 0.5, colors.lightgrey)]))
        story += [table, Spacer(1, 0.4 * cm)]

    for line in (draft_text or format_report_text(report)).splitlines():
        if not line.strip():
            story.append(Spacer(1, 0.25 * cm))
        elif line.isupper() and len(line) < 70:
            story.append(Paragraph(escape(line), styles["Heading3"]))
        else:
            story.append(Paragraph(escape(line), styles["BodyText"]))

    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, title="PneumoniaDx-VL report",
                      leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm).build(story)
    return out.getvalue()


def report_to_json(report):
    return json.dumps({k: v for k, v in report.items() if k != "heatmap"}, indent=2)


# --------------------------------------------------------------------------
# Streamlit UI
# --------------------------------------------------------------------------
def run_streamlit_app():
    st.set_page_config(page_title="PneumoniaDx-VL", layout="wide")
    st.title("PneumoniaDx-VL - Multimodal Chest X-Ray & Clinical Report")
    st.warning(DISCLAIMER)

    model, ckpt_path, model_msg = st.cache_resource(
        show_spinner="Loading DenseNet-121...")(load_vision_model_ex)()

    with st.sidebar:
        st.header("System status")
        if model is not None:
            st.success(model_msg)
        else:
            st.error(model_msg)
        if fusion_fuse is None:
            st.error(f"Fusion module not loaded: {FUSION_ERROR}")
        else:
            st.caption(f"Fusion: text weight {TEXT_WEIGHT}, threshold {THRESHOLD} (baseline, rule-based text)")
        allow_demo = st.checkbox(
            "Enable DEMO mode (untrained heuristic, NOT a real prediction)",
            value=os.environ.get("PNEUMONIADX_ALLOW_DEMO") == "1",
            disabled=model is not None)
        st.caption("Proposal target: Grad-CAM in under 2 seconds.")

    if fusion_fuse is None:
        st.stop()

    left, right = st.columns([1, 1])
    with left:
        uploaded = st.file_uploader("Upload chest X-ray (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])
    with right:
        clinical_text = st.text_area(
            "Clinical notes / symptoms (optional)", height=130,
            placeholder="Example: Patient reports fever, productive cough and shortness of breath.")

    if uploaded is None:
        st.info("Upload a chest X-ray to begin.")
        return

    raw = uploaded.getvalue()
    try:
        rgb = load_image_from_bytes(raw)
    except ValueError as err:
        st.error(str(err))
        return

    # The slow part (inference + Grad-CAM) is cached per image; editing the text only re-fuses.
    cache_key = (hashlib.sha256(raw).hexdigest(), model is not None, bool(allow_demo))
    cached = st.session_state.get("analysis_cache")
    if not cached or cached["key"] != cache_key:
        try:
            with st.spinner("Analysing X-ray..."):
                analysis = analyze_image(rgb, model=model, allow_demo=allow_demo)
        except ModelNotAvailableError:
            st.error("No trained model is loaded, so no prediction can be shown. "
                     "See the system status in the sidebar.")
            return
        st.session_state["analysis_cache"] = {"key": cache_key, "analysis": analysis}
    else:
        analysis = cached["analysis"]

    report = fuse_report(analysis, clinical_text, ckpt_path=ckpt_path)

    if report["demo_mode"]:
        st.error("DEMO MODE: the numbers below come from a brightness heuristic, not a trained model. "
                 "They are meaningless medically.")
    for w in report["warnings"]:
        st.warning(w)

    col1, col2 = st.columns(2)
    with col1:
        st.image(rgb, caption="Uploaded X-ray", use_container_width=True)
    with col2:
        if report["heatmap"] is not None:
            st.image(report["heatmap"], caption="Grad-CAM overlay (regions that raised the Pneumonia score)",
                     use_container_width=True)
            ok = report["gradcam_s"] is not None and report["gradcam_s"] <= GRADCAM_TARGET_SECONDS
            st.caption(f"Grad-CAM time: {report['gradcam_s']:.2f} s "
                       f"({'within' if ok else 'above'} the 2 s target)")
        else:
            st.info("Grad-CAM is not available (needs a loaded DenseNet-121 model).")

    st.subheader("Diagnostic summary (baseline fusion)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("X-ray score", f"{report['vision_prob']:.4f}")
    m2.metric("Text score", "N/A" if report["text_score"] is None else f"{report['text_score']:.4f}")
    m3.metric("Fused score", f"{report['fused_prob']:.4f}")
    m4.metric("Result", result_phrase(report))
    st.progress(min(1.0, max(0.0, report["fused_prob"])),
                text=f"Fused score vs. decision threshold {THRESHOLD}")

    st.write("**Verification:** " + report["verification"])
    st.write("**Symptoms detected:** " + (", ".join(report["symptoms_found"]) or "none / no text provided"))
    st.caption(f"Vision source: {report['vision_mode']} | Fusion mode: {report['fusion_mode']} | "
               f"Inference: {report['inference_s']:.2f} s")

    st.subheader("Report draft (editable)")
    digest = hashlib.sha256((format_report_text(report)).encode()).hexdigest()[:12]
    draft = st.text_area("Edit the draft before downloading", value=format_report_text(report),
                         height=420, key=f"draft_{digest}")

    d1, d2, d3 = st.columns(3)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    d1.download_button("Download TXT", draft, file_name=f"pneumoniadx_report_{stamp}.txt", mime="text/plain")
    d2.download_button("Download JSON", report_to_json(report), file_name=f"pneumoniadx_report_{stamp}.json",
                       mime="application/json")
    pdf = build_pdf(report, rgb=rgb, draft_text=draft)
    if pdf is not None:
        d3.download_button("Download PDF", pdf, file_name=f"pneumoniadx_report_{stamp}.pdf",
                           mime="application/pdf")
    else:
        d3.caption("PDF export needs ReportLab: pip install reportlab")

    st.info(DISCLAIMER)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def run_cli(argv=None):
    parser = argparse.ArgumentParser(description="PneumoniaDx-VL CLI report generator (research prototype)")
    parser.add_argument("--image", required=True, help="Path to chest X-ray image")
    parser.add_argument("--text", default="", help="Clinical text / symptoms")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON")
    parser.add_argument("--demo", action="store_true",
                        help="Allow the untrained DEMO heuristic when no model is available")
    parser.add_argument("--pdf", metavar="PATH", help="Also save a PDF report")
    parser.add_argument("--heatmap", metavar="PATH", help="Also save the Grad-CAM overlay (PNG)")
    args = parser.parse_args(argv)

    try:
        rgb = load_image_from_bytes(Path(args.image).read_bytes())
    except (OSError, ValueError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2

    model, ckpt_path, model_msg = load_vision_model_ex()
    allow_demo = args.demo or os.environ.get("PNEUMONIADX_ALLOW_DEMO") == "1"
    try:
        report = build_report(rgb, args.text, model=model, ckpt_path=ckpt_path, allow_demo=allow_demo)
    except ModelNotAvailableError:
        print(f"Error: no prediction possible. {model_msg}\n"
              "Use --demo only to test the pipeline (results are NOT valid).", file=sys.stderr)
        return 2
    except RuntimeError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2

    print(report_to_json(report) if args.json else format_report_text(report))
    if args.heatmap and report["heatmap"] is not None:
        Image.fromarray(report["heatmap"]).save(args.heatmap)
    if args.pdf:
        pdf = build_pdf(report, rgb=rgb)
        if pdf is None:
            print("PDF not saved: ReportLab is not installed (pip install reportlab).", file=sys.stderr)
        else:
            Path(args.pdf).write_bytes(pdf)
    return 0


if __name__ == "__main__":
    is_streamlit_ctx = False
    if st is not None:
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            is_streamlit_ctx = get_script_run_ctx() is not None
        except Exception:  # noqa: BLE001
            is_streamlit_ctx = False

    if is_streamlit_ctx or os.environ.get("STREAMLIT_SERVER_PORT") is not None:
        run_streamlit_app()
    else:
        sys.exit(run_cli())
