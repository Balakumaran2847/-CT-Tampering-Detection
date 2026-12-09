
from pathlib import Path
import torch
import torch.nn as nn
import pydicom
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "ct_model.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten()
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 32 * 32, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

model = CNN().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

def predict(image_path):
    path = Path(image_path)

    if path.suffix.lower() == ".dcm":
        image = pydicom.dcmread(path).pixel_array.astype(np.float32)
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        image = Image.fromarray(image.astype(np.uint8))
    else:
        image = Image.open(path).convert("L")

    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        prediction = model(tensor).argmax(1).item()

    classes = ["legitimate", "tampered"]
    print("Prediction:", classes[prediction])

if __name__ == "__main__":
    path = input("Enter CT image path: ").strip().strip('"')
    predict(path)
