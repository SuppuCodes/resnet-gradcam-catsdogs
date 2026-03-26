import torch
import torch.nn.functional as F
import cv2
import numpy as np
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
# Hook for Grad-CAM
# ======================
gradients = None
activations = None


def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]


def forward_hook(module, input, output):
    global activations
    activations = output


# 👉 Hook last conv layer (layer4)
target_layer = model.model.layer4
target_layer.register_forward_hook(forward_hook)
target_layer.register_backward_hook(backward_hook)


# ======================
# Transform
# ======================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ======================
# Grad-CAM Function
# ======================
def generate_gradcam(image_path):
    global gradients, activations

    image = Image.open(image_path).convert("RGB")
    img_np = np.array(image)

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # Forward
    output = model(input_tensor)
    pred_class = output.argmax().item()

    # Backward
    model.zero_grad()
    class_score = output[0, pred_class]
    class_score.backward()

    # Compute weights
    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])

    # Weight activations
    for i in range(activations.shape[1]):
        activations[:, i, :, :] *= pooled_gradients[i]

    heatmap = torch.mean(activations, dim=1).squeeze()
    heatmap = F.relu(heatmap)

    heatmap /= torch.max(heatmap)

    heatmap = heatmap.cpu().detach().numpy()

    # Resize heatmap
    heatmap = cv2.resize(heatmap, (img_np.shape[1], img_np.shape[0]))

    # Convert to color
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Overlay
    superimposed_img = heatmap * 0.4 + img_np
    superimposed_img = np.uint8(superimposed_img)

    return superimposed_img, CLASS_NAMES[pred_class]


# ======================
# Run
# ======================
if __name__ == "__main__":
    img_path = "dataset/test/cats/cat.0.jpg" # change this
    #img_path = "dataset/test/dogs/dog.0.jpg"

    result_img, label = generate_gradcam(img_path)

    cv2.imwrite("gradcam_output.jpg", result_img)

    print(f"Prediction: {label}")
    print("Grad-CAM saved as gradcam_output.jpg")