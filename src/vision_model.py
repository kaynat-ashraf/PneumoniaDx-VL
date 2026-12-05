import torch
import torch.nn as nn
from torchvision import models, transforms

class DenseNetClassifier(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        self.backbone = models.densenet121(weights=weights)
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)

def get_xray_transforms(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

if __name__ == "__main__":
    model = DenseNetClassifier(num_classes=2, pretrained=False)
    dummy = torch.randn(1, 3, 224, 224)
    out = model(dummy)
    print("DenseNet-121 test output shape:", out.shape)
