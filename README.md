# resnet-gradcam-catsdogs

Explainable Image Classification using ResNet and Grad-CAM on Cats vs Dogs dataset

# ResNet Grad-CAM: Cats vs Dogs Classifier

This project builds a deep learning image classifier using ResNet18 to distinguish between cats and dogs, and applies Grad-CAM to visualize model decisions.

---

## Features

- Transfer Learning using ResNet18
- Custom training pipeline (PyTorch)
- Dataset preparation & splitting
- High accuracy (~99%)
- Grad-CAM visualization for explainability

---

## Project Structure

resnet-gradcam-catsdogs/
│
├── data/
│ ├── prepare_dataset.py
│ ├── loader.py
│
├── dataset/
│ ├── train/
│ ├── test/
│
├── models/
│ └── model.py
│
├── training/
│ └── train.py
│
├── explainability/
│ └── gradcam.py
│
├── inference/
│ ├── inference.py
│ └── predict.py
│
├── outputs/
├── resnet_catsdogs.pth
├── requirements.txt
└── README.md

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Preparation

- Place raw images in train/ folder:

  train/
  cat.0.jpg
  dog.0.jpg

- Run:

- python data/prepare_dataset.py

## Training

- python -m training.train

## Grad-CAM Visualization

- python -m explainability.gradcam

Output:

- gradcam_output.jpg

## Results

- Train Accuracy: ~99%
- Test Accuracy: ~99%
- Model: ResNet18 (fine-tuned)

## Explainability

- Grad-CAM highlights important regions in the image that influenced the model's prediction.

# Tech Stack

- Python
- PyTorch
- Torchvision
- OpenCV
- PIL

## Future Improvements

- Add web app (Streamlit)
- Support more classes
- Deploy model

## Author

Supraja Katta
