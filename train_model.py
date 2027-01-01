# structure:
# load dataset
# load model
# train model
# evaluate model
# save results

import os
import json
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


def get_data_loaders(data_dir="data", batch_size=16, use_augmentation=False):
    """
    Creates train and test dataloaders.
    """
    if use_augmentation:
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])
        ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transform)
    test_dataset = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=test_transform)

    if train_dataset.class_to_idx != test_dataset.class_to_idx:
        raise ValueError("Train and evaluation class mappings must match.")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, train_dataset.classes


def build_model(num_classes, experiment_type, *, pretrained=True):
    """
    Builds the model based on the experiment.

    experiment_type options:
    - "from_scratch"
    - "feature_extraction"
    - "fine_tuning"
    """
    if experiment_type == "from_scratch":
        model = models.resnet18(weights=None)

    elif experiment_type in ["feature_extraction", "fine_tuning"]:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)

    else:
        raise ValueError("Invalid experiment_type. Choose from 'from_scratch', 'feature_extraction', 'fine_tuning'.")

    # Replace final layer
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # Freeze layers only for feature extraction
    if experiment_type == "feature_extraction":
        for param in model.parameters():
            param.requires_grad = False
        for param in model.fc.parameters():
            param.requires_grad = True
    return model


def get_optimizer(model, learning_rate=0.001):
    """
    Optimizer only updates trainable parameters.
    """
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    return optim.Adam(trainable_params, lr=learning_rate)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, preds = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    epoch_loss = running_loss / len(loader)
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

    epoch_loss = running_loss / len(loader)
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def run_experiment(
    experiment_type,
    data_dir="data",
    batch_size=16,
    epochs=10,
    learning_rate=0.001,
    use_augmentation=False,
    save_dir="results"
):
    """
    Runs one full training experiment and saves results.
    """
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nRunning experiment: {experiment_type}")
    print("Using device:", device)

    train_loader, test_loader, class_names = get_data_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        use_augmentation=use_augmentation
    )

    num_classes = len(class_names)
    print("Number of classes:", num_classes)

    model = build_model(num_classes=num_classes, experiment_type=experiment_type)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer(model, learning_rate=learning_rate)

    history = {
        "class_names": class_names,
        "experiment_type": experiment_type,
        "use_augmentation": use_augmentation,
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": []
    }

    best_model_wts = copy.deepcopy(model.state_dict())
    best_test_acc = 0.0

    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Test  Loss: {test_loss:.4f} | Test  Acc: {test_acc:.4f}")
        print("-" * 40)

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_model_wts = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_model_wts)

    model_path = os.path.join(save_dir, f"{experiment_type}_model.pth")
    results_path = os.path.join(save_dir, f"{experiment_type}_results.json")

    torch.save(model.state_dict(), model_path)

    with open(results_path, "w") as f:
        json.dump(history, f, indent=4)

    print(f"Saved model to: {model_path}")
    print(f"Saved results to: {results_path}")

    return history


if __name__ == "__main__":


    # Example single run
    run_experiment(
        experiment_type="feature_extraction",
        data_dir="data",
        batch_size=16,
        epochs=10,
        learning_rate=0.001,
        use_augmentation=False,
        save_dir="results"
    )