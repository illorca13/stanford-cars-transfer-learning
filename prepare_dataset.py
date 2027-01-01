import argparse
import os
import shutil
import random
from scipy.io import loadmat

random.seed(42)

# -----------------------------
# Paths
# -----------------------------
parser = argparse.ArgumentParser(description="Prepare Stanford Cars ImageFolder splits")
parser.add_argument("--archive", default="archive")
parser.add_argument("--output", default="data")
parser.add_argument("--max-classes", type=int, default=196)
args = parser.parse_args()
archive_path = args.archive
devkit_path = os.path.join(archive_path, "car_devkit", "devkit")
train_images_path = os.path.join(archive_path, "cars_train", "cars_train")
train_annos_path = os.path.join(devkit_path, "cars_train_annos.mat")

output_path = args.output
if os.path.isdir(output_path) and os.listdir(output_path):
    raise SystemExit("Output folder must be empty to avoid mixing old splits.")

# -----------------------------
# Create output folders
# -----------------------------
os.makedirs(os.path.join(output_path, "train"), exist_ok=True)
os.makedirs(os.path.join(output_path, "test"), exist_ok=True)

# -----------------------------
# Load labeled training annotations
# -----------------------------
train_data = loadmat(train_annos_path)
train_annos = train_data["annotations"][0]

# -----------------------------
# Group image names by class
# -----------------------------
images_by_class = {}

for ann in train_annos:
    class_id = int(ann[4][0][0])
    image_name = ann[5][0]

    if class_id > args.max_classes:
        continue

    if class_id not in images_by_class:
        images_by_class[class_id] = []

    images_by_class[class_id].append(image_name)

# -----------------------------
# Split each class into 80% train / 20% test
# -----------------------------
for class_id, image_list in images_by_class.items():
    random.shuffle(image_list)

    split_index = int(0.8 * len(image_list))
    train_images = image_list[:split_index]
    test_images = image_list[split_index:]

    train_class_folder = os.path.join(output_path, "train", f"class_{class_id}")
    test_class_folder = os.path.join(output_path, "test", f"class_{class_id}")

    os.makedirs(train_class_folder, exist_ok=True)
    os.makedirs(test_class_folder, exist_ok=True)

    for image_name in train_images:
        source = os.path.join(train_images_path, image_name)
        destination = os.path.join(train_class_folder, image_name)
        shutil.copy(source, destination)

    for image_name in test_images:
        source = os.path.join(train_images_path, image_name)
        destination = os.path.join(test_class_folder, image_name)
        shutil.copy(source, destination)

print("Dataset organized successfully.")