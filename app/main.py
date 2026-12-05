import io
import torch
from fastapi import FastAPI, File, UploadFile
from PIL import Image
from src.vision_model import DenseNetClassifier, get_xray_transforms

app = FastAPI(title="PneumoniaDx-VL 50% FYP-I Prototype")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DenseNetClassifier(num_classes=2, pretrained=False).to(device)
model.eval()
transform = get_xray_transforms(image_size=224)

@app.get("/")
def health():
    return {"status": "ok", "project": "PneumoniaDx-VL", "device": str(device)}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    content = await file.read()
    image = Image.open(io.BytesIO(content)).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    pneumonia_prob = float(probs[1].item())
    label = "Pneumonia" if pneumonia_prob >= 0.5 else "Normal / Non-Pneumonia"
    return {"prediction": label, "pneumonia_probability": round(pneumonia_prob, 4)}
