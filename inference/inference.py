import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

from models.model import ResNetClassifier


# ======================
# Config
# ======================
MODEL_PATH = "resnet_catsdogs.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["cat", "dog"]


# ======================
# Load Model
# ======================
model = ResNetClassifier(num_classes=2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()


# ======================
# Image Transform
# ======================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ======================
# Predict Function
# ======================
def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)

    return CLASS_NAMES[predicted.item()]


# ======================
# Run Prediction
# ======================
if __name__ == "__main__":
    img_path = "test.jpg"  # change this to your image
    result = predict_image(img_path)
    print(f"Prediction: {result}")