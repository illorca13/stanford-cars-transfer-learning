"""Predict a car class from a locally trained checkpoint."""
import argparse
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms, models
import torch.nn as nn
from scipy.io import loadmat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("results/feature_extraction_model.pth"))
    parser.add_argument("--train-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--metadata", type=Path,
                        default=Path("archive/car_devkit/devkit/cars_meta.mat"))
    args = parser.parse_args()
    names = [c[0] for c in loadmat(args.metadata)["class_names"][0]]
    folders = sorted(p.name for p in args.train_dir.iterdir()
                     if p.is_dir() and p.name.startswith("class_"))
    class_names = [names[int(folder.split("_")[1])-1] for folder in folders]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    with torch.no_grad():
        probs = model(transform(Image.open(args.image).convert("RGB")).unsqueeze(0)).softmax(1)[0]
    confidence, idx = probs.max(0)
    print("Predicted class:", class_names[idx.item()])
    print(f"Confidence: {confidence.item():.4f}")


if __name__ == "__main__":
    main()
