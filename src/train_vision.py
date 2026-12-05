from pathlib import Path
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from vision_model import DenseNetClassifier, get_xray_transforms

CSV_PATH = Path("data/balanced_pneumonia_sample.csv")
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 2
LR = 1e-4


def pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


class PneumoniaSampleDataset(Dataset):
    def __init__(self, df: pd.DataFrame, path_col: str | None, label_col: str | None, transform=None):
        self.df = df.reset_index(drop=True)
        self.path_col = path_col
        self.label_col = label_col
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        # Agar CSV mein image path column mojood hai tou real image load karein, warna dummy tensor
        if self.path_col and pd.notna(row[self.path_col]):
            img_path = Path(str(row[self.path_col]))
            if not img_path.is_absolute() and not img_path.exists():
                img_path = Path("data") / img_path
            if img_path.exists():
                image = Image.open(img_path).convert("RGB")
                tensor_img = self.transform(image) if self.transform else image
            else:
                tensor_img = torch.randn(3, IMAGE_SIZE, IMAGE_SIZE)
        else:
            tensor_img = torch.randn(3, IMAGE_SIZE, IMAGE_SIZE)

        if self.label_col and pd.notna(row[self.label_col]):
            label = float(row[self.label_col])
        else:
            label = 0.0

        return tensor_img, torch.tensor(label, dtype=torch.float32)


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV nahi mili: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    print("Total rows:", len(df))
    print("Columns:", list(df.columns))

    path_col = pick_column(df, ["image_path", "path", "img_path", "filepath", "file_path"])
    label_col = pick_column(df, ["label", "target", "pneumonia", "Pneumonia"])
    print(f"Detected path_col={path_col}, label_col={label_col}")

    dataset = PneumoniaSampleDataset(
        df=df,
        path_col=path_col,
        label_col=label_col,
        transform=get_xray_transforms(IMAGE_SIZE),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DenseNetClassifier(num_classes=1, pretrained=False).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print("Using device:", device)
    model.train()
    for epoch in range(1, EPOCHS + 1):
        running_loss = 0.0
        for step, (images, targets) in enumerate(loader, start=1):
            images = images.to(device)
            targets = targets.to(device).unsqueeze(1)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / max(len(loader), 1)
        print(f"Epoch [{epoch}/{EPOCHS}] - Avg Loss: {avg_loss:.4f}")


if __name__ == "__main__":
    main()