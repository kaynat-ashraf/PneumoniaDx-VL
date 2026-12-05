from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms


DEFAULT_CHECKPOINT = Path("models/densenet121_pneumonia.pt")


def get_preprocess():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_xray_transforms(train: bool = True):
    if train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return get_preprocess()


def build_densenet121(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    if pretrained:
        try:
            weights = models.DenseNet121_Weights.DEFAULT
            model = models.densenet121(weights=weights)
        except Exception as exc:
            print(f"Pretrained weights download fallback (using weights=None): {exc}")
            model = models.densenet121(weights=None)
    else:
        model = models.densenet121(weights=None)

    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    return model


class DenseNetClassifier(nn.Module):
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        self.backbone = build_densenet121(num_classes=num_classes, pretrained=pretrained)

    def forward(self, x):
        return self.backbone(x)


def load_vision_model(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT,
    device: torch.device | None = None,
    pretrained: bool = True,
) -> tuple[nn.Module, torch.device]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_densenet121(num_classes=2, pretrained=pretrained)
    ckpt = Path(checkpoint_path)
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=False)

    model.to(device)
    model.eval()
    return model, device


def predict_image_prob(
    image_path: Path | str,
    model: nn.Module,
    device: torch.device,
    fallback_prob: float = 0.45,
) -> float:
    try:
        preprocess = get_preprocess()
        with Image.open(Path(image_path)) as img:
            tensor = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
            prob_1 = float(F.softmax(logits, dim=1)[0, 1].item())
        return prob_1
    except Exception:
        return fallback_prob


if __name__ == "__main__":
    test_model = build_densenet121(num_classes=2, pretrained=False)
    test_model.eval()
    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = test_model(dummy_input)
    print("DenseNet-121 test output shape:", out.shape)