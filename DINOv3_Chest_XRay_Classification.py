"""
DINOv3-Based Prototype-Assisted Semi-Supervised Learning
for Multi-Class Chest X-Ray Classification

Exported from the original Google Colab notebook.
Run in Google Colab or adapt paths/dependencies for your environment.
"""


# ==============================================================================
# CODE CELL 1


# CELL -1: Mount Google Drive and create a new project folder

from google.colab import drive
from pathlib import Path
import os

# 1. Mount Google Drive at a clean location
MOUNT_POINT = "/content/gdrive"

os.makedirs(MOUNT_POINT, exist_ok=True)

drive.mount(MOUNT_POINT)

# 2. Create a new project folder
BASE_DIR = Path(
    "/content/gdrive/MyDrive/FAM_GALNet_Research_Final_V2"
)

BASE_DIR.mkdir(parents=True, exist_ok=True)

# 3. Create project subfolders
DATA_DIR = BASE_DIR / "dataset"
SPLIT_DIR = BASE_DIR / "splits"
FEATURE_DIR = BASE_DIR / "features"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
RESULT_DIR = BASE_DIR / "results"
LOG_DIR = BASE_DIR / "logs"

for folder in [
    DATA_DIR,
    SPLIT_DIR,
    FEATURE_DIR,
    CHECKPOINT_DIR,
    RESULT_DIR,
    LOG_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

# 4. Display folder structure
print("\n========== PROJECT INITIALIZATION ==========")

print("Project folder:", BASE_DIR)
print("\nCreated directories:")

for folder in BASE_DIR.iterdir():
    print("  📁", folder.name)

print("\nNew project folder created successfully!")

# ==============================================================================
# CODE CELL 2


# CELL 2: Download and inspect the chest X-ray dataset

import kagglehub
from pathlib import Path
from collections import Counter
from PIL import Image

# -----------------------------------------
# 1. Download dataset
# -----------------------------------------

print("Downloading chest X-ray dataset...")

dataset_path = kagglehub.dataset_download(
    "jtiptj/chest-xray-pneumoniacovid19tuberculosis"
)

DATASET_SOURCE = Path(dataset_path)

print("\nDataset downloaded successfully!")
print("Dataset location:", DATASET_SOURCE)

# -----------------------------------------
# 2. Inspect folder structure
# -----------------------------------------

print("\n========== DATASET FOLDER STRUCTURE ==========")

for path in sorted(DATASET_SOURCE.rglob("*")):
    if path.is_dir():
        relative_path = path.relative_to(DATASET_SOURCE)
        depth = len(relative_path.parts)

        if depth <= 3:
            print("  " * depth + path.name + "/")

# -----------------------------------------
# 3. Find all image files
# -----------------------------------------

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

image_files = [
    path for path in DATASET_SOURCE.rglob("*")
    if path.is_file()
    and path.suffix.lower() in IMAGE_EXTENSIONS
]

print("\n========== DATASET SUMMARY ==========")
print("Total image files:", len(image_files))

# -----------------------------------------
# 4. Count images by parent folder
# -----------------------------------------

class_counts = Counter(
    path.parent.name.upper()
    for path in image_files
)

print("\nImage counts by immediate parent folder:")

for class_name, count in sorted(class_counts.items()):
    print(f"{class_name:20s}: {count}")

# -----------------------------------------
# 5. Image format distribution
# -----------------------------------------

format_counts = Counter(
    path.suffix.lower()
    for path in image_files
)

print("\nImage formats:")

for extension, count in sorted(format_counts.items()):
    print(f"{extension:10s}: {count}")

# -----------------------------------------
# 6. Inspect sample images
# -----------------------------------------

print("\n========== SAMPLE IMAGE INSPECTION ==========")

for image_path in image_files[:5]:
    try:
        with Image.open(image_path) as img:
            print(
                image_path.name,
                "| Size:", img.size,
                "| Mode:", img.mode,
                "| Format:", img.format
            )
    except Exception as error:
        print(
            "Could not read:",
            image_path.name,
            "|",
            error
        )

print("\nCell 2 completed successfully!")

# ==============================================================================
# CODE CELL 3


# CELL 3: Validate images and detect exact duplicates

import hashlib
import pandas as pd
from PIL import Image
from pathlib import Path
from collections import Counter, defaultdict
from tqdm.auto import tqdm

# -----------------------------------------
# 1. Define original dataset splits
# -----------------------------------------

SPLIT_NAMES = ["train", "val", "test"]

CLASS_FOLDER_MAP = {
    "COVID19": "COVID19",
    "NORMAL": "NORMAL",
    "PNEUMONIA": "PNEUMONIA",
    "TURBERCULOSIS": "TURBERCULOSIS"
}

# -----------------------------------------
# 2. Collect image metadata
# -----------------------------------------

records = []
corrupted_files = []

print("Inspecting and validating all images...")

for split_name in SPLIT_NAMES:

    for class_name, folder_name in CLASS_FOLDER_MAP.items():

        class_dir = DATASET_SOURCE / split_name / folder_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Missing directory: {class_dir}"
            )

        files_in_class = [
            p for p in class_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        for image_path in tqdm(
            files_in_class,
            desc=f"{split_name}/{class_name}"
        ):

            try:
                # Verify image integrity
                with Image.open(image_path) as img:
                    img.verify()

                # Reopen to read dimensions
                with Image.open(image_path) as img:
                    width, height = img.size
                    image_format = img.format
                    image_mode = img.mode

                # Calculate exact file hash
                sha256 = hashlib.sha256()

                with open(image_path, "rb") as file:
                    for chunk in iter(
                        lambda: file.read(1024 * 1024),
                        b""
                    ):
                        sha256.update(chunk)

                records.append({
                    "path": str(image_path),
                    "filename": image_path.name,
                    "split": split_name,
                    "class_name": class_name,
                    "width": width,
                    "height": height,
                    "format": image_format,
                    "mode": image_mode,
                    "sha256": sha256.hexdigest()
                })

            except Exception as error:
                corrupted_files.append({
                    "path": str(image_path),
                    "split": split_name,
                    "class_name": class_name,
                    "error": str(error)
                })

# -----------------------------------------
# 3. Create inventory dataframe
# -----------------------------------------

inventory_df = pd.DataFrame(records)

print("\n========== IMAGE VALIDATION ==========")
print("Total discovered images :", len(image_files))
print("Valid images             :", len(inventory_df))
print("Corrupted images         :", len(corrupted_files))

# -----------------------------------------
# 4. Detect exact duplicate images
# -----------------------------------------

hash_groups = defaultdict(list)

for index, row in inventory_df.iterrows():
    hash_groups[row["sha256"]].append(index)

duplicate_groups = {
    sha: indices
    for sha, indices in hash_groups.items()
    if len(indices) > 1
}

duplicate_indices = [
    index
    for indices in duplicate_groups.values()
    for index in indices
]

duplicate_df = inventory_df.loc[
    duplicate_indices
].copy()

# -----------------------------------------
# 5. Check duplicate distribution
# -----------------------------------------

cross_split_groups = []

for sha, indices in duplicate_groups.items():

    group = inventory_df.loc[indices]

    if group["split"].nunique() > 1:

        cross_split_groups.append({
            "sha256": sha,
            "paths": group["path"].tolist(),
            "splits": group["split"].tolist(),
            "classes": group["class_name"].tolist()
        })

print("\n========== DUPLICATE ANALYSIS ==========")
print("Unique image hashes       :", len(hash_groups))
print("Duplicate hash groups     :", len(duplicate_groups))
print("Images involved in groups :", len(duplicate_indices))
print("Extra duplicate copies    :", len(duplicate_indices) - len(duplicate_groups))
print("Cross-split duplicate groups:", len(cross_split_groups))

# -----------------------------------------
# 6. Display split and class distribution
# -----------------------------------------

print("\n========== ORIGINAL SPLIT DISTRIBUTION ==========")

split_distribution = pd.crosstab(
    inventory_df["split"],
    inventory_df["class_name"]
)

print(split_distribution)

print("\n========== IMAGE DIMENSION SUMMARY ==========")

print(
    inventory_df[
        ["width", "height"]
    ].describe().round(2)
)

# -----------------------------------------
# 7. Save audit files
# -----------------------------------------

inventory_path = SPLIT_DIR / "raw_dataset_inventory.csv"

inventory_df.to_csv(
    inventory_path,
    index=False
)

duplicate_path = SPLIT_DIR / "duplicate_images.csv"

duplicate_df.to_csv(
    duplicate_path,
    index=False
)

corrupted_path = SPLIT_DIR / "corrupted_images.csv"

pd.DataFrame(corrupted_files).to_csv(
    corrupted_path,
    index=False
)

print("\n========== SAVED FILES ==========")
print("Inventory :", inventory_path)
print("Duplicates:", duplicate_path)
print("Corrupted :", corrupted_path)

print("\nCell 3 completed successfully!")

# ==============================================================================
# CODE CELL 4


# Set random seed
SEED = 42

import random
import numpy as np
import torch

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Random seed initialized:", SEED)

# ==============================================================================
# CODE CELL 5


print("========== DATASET CLASS NAMES ==========")

print("Actual classes in dataset:")
print(inventory_df["class_name"].value_counts())

print("\nClasses used in splitting:")
print(CLASS_NAMES)

print("\n========== CLASS NAME CHECK ==========")

for name in CLASS_NAMES:
    count = len(unique_df[unique_df["class_name"] == name])
    print(f"{name}: {count} images")

# ==============================================================================
# CODE CELL 6


# CELL 4: Remove exact duplicates and create new dataset splits

import re
import pandas as pd
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    GroupShuffleSplit
)

# -----------------------------------------
# 1. Remove exact duplicate images
# -----------------------------------------

print("Removing exact duplicate copies...")

unique_df = (
    inventory_df
    .sort_values(["sha256", "path"])
    .drop_duplicates(subset="sha256", keep="first")
    .reset_index(drop=True)
)

print("Original valid images :", len(inventory_df))
print("Unique images         :", len(unique_df))
print("Removed duplicates    :", len(inventory_df) - len(unique_df))

# -----------------------------------------
# 2. Extract pneumonia patient identifiers
# -----------------------------------------

def extract_patient_group(row):
    filename = row["filename"]

    if row["class_name"] == "PNEUMONIA":
        match = re.search(r"person(\d+)", filename, re.IGNORECASE)

        if match:
            return "person_" + match.group(1)

    # For classes without a reliable patient ID,
    # use a unique image-level group.
    return "image_" + row["sha256"]


unique_df["patient_group"] = unique_df.apply(
    extract_patient_group,
    axis=1
)

pneumonia_df = unique_df[
    unique_df["class_name"] == "PNEUMONIA"
]

missing_pneumonia_ids = pneumonia_df[
    pneumonia_df["patient_group"].str.startswith("image_")
]

print("\n========== PATIENT GROUP AUDIT ==========")
print("Pneumonia images          :", len(pneumonia_df))
print("Pneumonia images with IDs :", len(pneumonia_df) - len(missing_pneumonia_ids))
print("Pneumonia without IDs     :", len(missing_pneumonia_ids))
print("Unique pneumonia groups  :", pneumonia_df["patient_group"].nunique())

# -----------------------------------------
# 3. Define splitting function
# -----------------------------------------

def split_class_dataframe(class_df, class_name):

    class_df = class_df.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    # Pneumonia: group by patient identifier.
    if class_name == "PNEUMONIA":

        groups = class_df["patient_group"].values

        first_split = GroupShuffleSplit(
            n_splits=1,
            test_size=0.30,
            random_state=SEED
        )

        train_idx, temp_idx = next(
            first_split.split(class_df, groups=groups)
        )

        train_part = class_df.iloc[train_idx].copy()
        temp_part = class_df.iloc[temp_idx].copy()

        second_split = GroupShuffleSplit(
            n_splits=1,
            test_size=0.50,
            random_state=SEED + 1
        )

        val_idx, test_idx = next(
            second_split.split(
                temp_part,
                groups=temp_part["patient_group"].values
            )
        )

        val_part = temp_part.iloc[val_idx].copy()
        test_part = temp_part.iloc[test_idx].copy()

    # Other classes: stratified image-level splitting.
    else:

        train_part, temp_part = train_test_split(
            class_df,
            test_size=0.30,
            random_state=SEED,
            shuffle=True
        )

        val_part, test_part = train_test_split(
            temp_part,
            test_size=0.50,
            random_state=SEED + 1,
            shuffle=True
        )

    train_part["split"] = "train"
    val_part["split"] = "validation"
    test_part["split"] = "test"

    return train_part, val_part, test_part


# -----------------------------------------
# 4. Generate class-wise splits
# -----------------------------------------

train_parts = []
val_parts = []
test_parts = []

for class_name in CLASS_NAMES:

    class_df = unique_df[
        unique_df["class_name"] == class_name
    ].copy()

    train_part, val_part, test_part = split_class_dataframe(
        class_df,
        class_name
    )

    train_parts.append(train_part)
    val_parts.append(val_part)
    test_parts.append(test_part)

# -----------------------------------------
# 5. Combine all classes
# -----------------------------------------

train_df = pd.concat(
    train_parts,
    ignore_index=True
)

validation_df = pd.concat(
    val_parts,
    ignore_index=True
)

test_df = pd.concat(
    test_parts,
    ignore_index=True
)

# Shuffle each split
train_df = train_df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

validation_df = validation_df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

test_df = test_df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

# -----------------------------------------
# 6. Verify split integrity
# -----------------------------------------

assert set(train_df["sha256"]).isdisjoint(
    set(validation_df["sha256"])
)

assert set(train_df["sha256"]).isdisjoint(
    set(test_df["sha256"])
)

assert set(validation_df["sha256"]).isdisjoint(
    set(test_df["sha256"])
)

# Verify pneumonia patient separation
train_patients = set(
    train_df.loc[
        train_df["class_name"] == "PNEUMONIA",
        "patient_group"
    ]
)

val_patients = set(
    validation_df.loc[
        validation_df["class_name"] == "PNEUMONIA",
        "patient_group"
    ]
)

test_patients = set(
    test_df.loc[
        test_df["class_name"] == "PNEUMONIA",
        "patient_group"
    ]
)

assert train_patients.isdisjoint(val_patients)
assert train_patients.isdisjoint(test_patients)
assert val_patients.isdisjoint(test_patients)

# -----------------------------------------
# 7. Display final split distribution
# -----------------------------------------

print("\n========== FINAL SPLIT DISTRIBUTION ==========")

split_summary = pd.DataFrame({
    "Training": train_df["class_name"].value_counts(),
    "Validation": validation_df["class_name"].value_counts(),
    "Testing": test_df["class_name"].value_counts()
}).fillna(0).astype(int)

print(split_summary)

print("\nTotal training images  :", len(train_df))
print("Total validation images:", len(validation_df))
print("Total testing images   :", len(test_df))
print("Total unique images    :", len(unique_df))

print("\n========== LEAKAGE CHECK ==========")
print("Train-validation patient overlap:", len(train_patients & val_patients))
print("Train-test patient overlap     :", len(train_patients & test_patients))
print("Validation-test patient overlap:", len(val_patients & test_patients))

# -----------------------------------------
# 8. Save final split CSV files
# -----------------------------------------

train_df.to_csv(
    SPLIT_DIR / "train.csv",
    index=False
)

validation_df.to_csv(
    SPLIT_DIR / "validation.csv",
    index=False
)

test_df.to_csv(
    SPLIT_DIR / "test.csv",
    index=False
)

print("\nSaved:")
print(SPLIT_DIR / "train.csv")
print(SPLIT_DIR / "validation.csv")
print(SPLIT_DIR / "test.csv")

print("\nCell 4 completed successfully!")

# ==============================================================================
# CODE CELL 7


# CELL 5: Create labelled and unlabelled training subsets

import numpy as np
import pandas as pd

# -----------------------------------------
# 1. Set experiment ratios
# -----------------------------------------

LABELLED_RATIO = 0.30
ADDITIONAL_LABELLED_RATIO = 0.20

# -----------------------------------------
# 2. Create reproducible stratified subsets
# -----------------------------------------

labelled_df, unlabelled_df = train_test_split(
    train_df,
    train_size=LABELLED_RATIO,
    stratify=train_df["class_name"],
    random_state=SEED
)

labelled_df = labelled_df.reset_index(drop=True)
unlabelled_df = unlabelled_df.reset_index(drop=True)

# -----------------------------------------
# 3. Create additional 20% labelled subset
# -----------------------------------------

labelled_20_df, unlabelled_80_df = train_test_split(
    train_df,
    train_size=ADDITIONAL_LABELLED_RATIO,
    stratify=train_df["class_name"],
    random_state=SEED
)

labelled_20_df = labelled_20_df.reset_index(drop=True)
unlabelled_80_df = unlabelled_80_df.reset_index(drop=True)

# -----------------------------------------
# 4. Verify no overlap
# -----------------------------------------

assert set(labelled_df["sha256"]).isdisjoint(
    set(unlabelled_df["sha256"])
)

assert len(labelled_df) + len(unlabelled_df) == len(train_df)

assert set(labelled_20_df["sha256"]).isdisjoint(
    set(unlabelled_80_df["sha256"])
)

# -----------------------------------------
# 5. Display 30% experiment distribution
# -----------------------------------------

print("\n========== 30% LABELLED EXPERIMENT ==========")

distribution_30 = pd.DataFrame({
    "Labelled": labelled_df["class_name"].value_counts(),
    "Unlabelled": unlabelled_df["class_name"].value_counts()
}).fillna(0).astype(int)

print(distribution_30)

print("\nLabelled samples  :", len(labelled_df))
print("Unlabelled samples:", len(unlabelled_df))

# -----------------------------------------
# 6. Display 20% experiment distribution
# -----------------------------------------

print("\n========== 20% LABELLED EXPERIMENT ==========")

distribution_20 = pd.DataFrame({
    "Labelled": labelled_20_df["class_name"].value_counts(),
    "Unlabelled": unlabelled_80_df["class_name"].value_counts()
}).fillna(0).astype(int)

print(distribution_20)

print("\nLabelled samples  :", len(labelled_20_df))
print("Unlabelled samples:", len(unlabelled_80_df))

# -----------------------------------------
# 7. Save experiment splits
# -----------------------------------------

labelled_df.to_csv(
    SPLIT_DIR / "labelled_30_percent.csv",
    index=False
)

unlabelled_df.to_csv(
    SPLIT_DIR / "unlabelled_70_percent.csv",
    index=False
)

labelled_20_df.to_csv(
    SPLIT_DIR / "labelled_20_percent.csv",
    index=False
)

unlabelled_80_df.to_csv(
    SPLIT_DIR / "unlabelled_80_percent.csv",
    index=False
)

# -----------------------------------------
# 8. Save validation and test copies
# -----------------------------------------

validation_df.to_csv(
    SPLIT_DIR / "validation_final.csv",
    index=False
)

test_df.to_csv(
    SPLIT_DIR / "test_final.csv",
    index=False
)

print("\nAll experiment splits saved successfully!")
print("Cell 5 completed successfully!")

# ==============================================================================
# CODE CELL 8


# CELL 6: Visualize representative images from all four classes

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SAMPLES_PER_CLASS = 4

fig, axes = plt.subplots(
    len(CLASS_NAMES),
    SAMPLES_PER_CLASS,
    figsize=(14, 12)
)

print("========== IMAGE QUALITY INSPECTION ==========")

for class_idx, class_name in enumerate(CLASS_NAMES):

    class_samples = (
        train_df[train_df["class_name"] == class_name]
        .sample(
            n=min(SAMPLES_PER_CLASS, len(
                train_df[train_df["class_name"] == class_name]
            )),
            random_state=SEED
        )
    )

    print(f"\n{DISPLAY_NAMES[class_idx]}")

    for sample_idx, (_, row) in enumerate(class_samples.iterrows()):

        image = Image.open(row["path"]).convert("L")
        image_array = np.array(image)

        axes[class_idx, sample_idx].imshow(
            image_array,
            cmap="gray"
        )

        axes[class_idx, sample_idx].set_title(
            f"{DISPLAY_NAMES[class_idx]}\n"
            f"{image_array.shape[1]} × {image_array.shape[0]}",
            fontsize=9
        )

        axes[class_idx, sample_idx].axis("off")

        print(
            f"  Image {sample_idx + 1}: "
            f"Shape={image_array.shape}, "
            f"Min={image_array.min()}, "
            f"Max={image_array.max()}, "
            f"Mean={image_array.mean():.2f}"
        )

plt.suptitle(
    "Chest X-ray Dataset: Representative Training Images",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()
plt.show()

print("\nCell 6 completed successfully!")

# ==============================================================================
# CODE CELL 9


# CELL 7: Load pretrained DINOv3 ViT-Small backbone

import timm
import torch

from timm.data import resolve_model_data_config

MODEL_NAME = "vit_small_patch16_dinov3.lvd1689m"

print("Loading pretrained DINOv3 model...")

backbone = timm.create_model(
    MODEL_NAME,
    pretrained=True,
    num_classes=0
)

backbone = backbone.to(DEVICE)
backbone.eval()

# Inspect the pretrained model's input configuration
data_config = resolve_model_data_config(backbone)

# Feature dimension
FEATURE_DIM = backbone.num_features

print("\n========== DINOV3 MODEL CONFIGURATION ==========")
print("Model name       :", MODEL_NAME)
print("Device           :", DEVICE)
print("Input size       :", data_config["input_size"])
print("Mean             :", data_config["mean"])
print("Standard deviation:", data_config["std"])
print("Interpolation    :", data_config["interpolation"])
print("Feature dimension:", FEATURE_DIM)

# Verify feature extraction with a dummy image
dummy_input = torch.randn(
    1,
    *data_config["input_size"]
).to(DEVICE)

with torch.no_grad():
    dummy_features = backbone(dummy_input)

print("\n========== FEATURE EXTRACTION CHECK ==========")
print("Input shape      :", tuple(dummy_input.shape))
print("Output shape     :", tuple(dummy_features.shape))

assert dummy_features.shape[-1] == FEATURE_DIM

print("\nCell 7 completed successfully!")

# ==============================================================================
# CODE CELL 10


# CELL 8: Create consistent chest X-ray preprocessing pipeline

import torchvision.transforms as T
from PIL import Image, ImageOps

INPUT_SIZE = 256

# DINOv3 normalization
MODEL_MEAN = data_config["mean"]
MODEL_STD = data_config["std"]

# Resize while preserving aspect ratio, then pad to square
class ChestXrayPreprocessor:

    def __init__(self, image_size=256):
        self.image_size = image_size

        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(
                mean=MODEL_MEAN,
                std=MODEL_STD
            )
        ])

    def __call__(self, image):

        # Convert grayscale image to RGB
        image = image.convert("RGB")

        # Resize while preserving aspect ratio
        image.thumbnail(
            (self.image_size, self.image_size),
            Image.Resampling.BICUBIC
        )

        # Pad to the required square dimensions
        width, height = image.size

        left = (self.image_size - width) // 2
        top = (self.image_size - height) // 2

        right = self.image_size - width - left
        bottom = self.image_size - height - top

        image = ImageOps.expand(
            image,
            border=(left, top, right, bottom),
            fill=(0, 0, 0)
        )

        return self.transform(image)


preprocess = ChestXrayPreprocessor(INPUT_SIZE)

# Test using one image from each class
print("========== PREPROCESSING VALIDATION ==========")

for class_name in CLASS_NAMES:

    sample_path = train_df[
        train_df["class_name"] == class_name
    ].iloc[0]["path"]

    image = Image.open(sample_path)

    processed_image = preprocess(image)

    print(
        f"{class_name:18s} | "
        f"Tensor shape: {tuple(processed_image.shape)} | "
        f"Min: {processed_image.min():.3f} | "
        f"Max: {processed_image.max():.3f}"
    )

    assert processed_image.shape == (3, 256, 256)
    assert torch.isfinite(processed_image).all()

print("\nAll preprocessing checks passed!")
print("Cell 8 completed successfully!")

# ==============================================================================
# CODE CELL 11


# CELL 9: Create PyTorch datasets and data loaders

from torch.utils.data import Dataset, DataLoader

# Map class names to numerical labels
CLASS_TO_IDX = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}

IDX_TO_CLASS = {
    index: DISPLAY_NAMES[index]
    for index in range(NUM_CLASSES)
}


class ChestXrayDataset(Dataset):

    def __init__(self, dataframe, transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image = Image.open(row["path"]).convert("L")
        image = self.transform(image)

        label = CLASS_TO_IDX[row["class_name"]]

        return image, label


# Create datasets
train_dataset = ChestXrayDataset(train_df, preprocess)
validation_dataset = ChestXrayDataset(validation_df, preprocess)
test_dataset = ChestXrayDataset(test_df, preprocess)

# CPU-friendly data loaders
NUM_WORKERS = 2

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=False
)

print("========== DATASET SUMMARY ==========")

print(f"Training samples   : {len(train_dataset)}")
print(f"Validation samples : {len(validation_dataset)}")
print(f"Testing samples    : {len(test_dataset)}")

print("\n========== BATCH VALIDATION ==========")

images, labels = next(iter(train_loader))

print("Image batch shape :", tuple(images.shape))
print("Label batch shape :", tuple(labels.shape))
print("Label values      :", labels.tolist()[:10])

assert images.shape[1:] == (3, 256, 256)
assert labels.min() >= 0
assert labels.max() < NUM_CLASSES

print("\nCell 9 completed successfully!")

# ==============================================================================
# CODE CELL 12


# CELL 10: Extract and cache DINOv3 features

import os
from tqdm.auto import tqdm

# Ensure the backbone remains frozen
backbone.eval()

for parameter in backbone.parameters():
    parameter.requires_grad = False


def extract_features(data_loader, split_name):

    all_features = []
    all_labels = []

    print(f"\nExtracting {split_name} features...")

    with torch.inference_mode():

        for images, labels in tqdm(data_loader):

            images = images.to(DEVICE)

            features = backbone(images)

            all_features.append(
                features.cpu()
            )

            all_labels.append(
                labels.cpu()
            )

    features_tensor = torch.cat(all_features, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)

    # Save cached features
    feature_path = FEATURE_DIR / f"{split_name}_features.pt"

    torch.save(
        {
            "features": features_tensor,
            "labels": labels_tensor
        },
        feature_path
    )

    print(f"\n{split_name} feature extraction completed")
    print("Feature shape:", tuple(features_tensor.shape))
    print("Label shape  :", tuple(labels_tensor.shape))
    print("Saved to     :", feature_path)

    return features_tensor, labels_tensor


# Extract each split
train_features, train_labels = extract_features(
    train_loader,
    "train"
)

validation_features, validation_labels = extract_features(
    validation_loader,
    "validation"
)

test_features, test_labels = extract_features(
    test_loader,
    "test"
)

print("\n========== FEATURE EXTRACTION SUMMARY ==========")

print("Training   :", tuple(train_features.shape))
print("Validation :", tuple(validation_features.shape))
print("Testing    :", tuple(test_features.shape))

assert train_features.shape == (len(train_dataset), FEATURE_DIM)
assert validation_features.shape == (len(validation_dataset), FEATURE_DIM)
assert test_features.shape == (len(test_dataset), FEATURE_DIM)

print("\nAll feature extraction checks passed!")
print("Cell 10 completed successfully!")

# ==============================================================================
# CODE CELL 13


# CELL 11: Align cached features with labelled/unlabelled splits

import numpy as np
import torch

# Map each training image path to its feature index
path_to_index = {
    str(path): index
    for index, path in enumerate(train_df["path"])
}

# Verify cached feature labels against original training labels
expected_labels = torch.tensor(
    [CLASS_TO_IDX[name] for name in train_df["class_name"]],
    dtype=torch.long
)

assert torch.equal(train_labels, expected_labels), (
    "Cached feature labels do not match training dataframe labels!"
)


def get_feature_indices(dataframe):

    paths = dataframe["path"].astype(str).tolist()

    missing_paths = [
        path for path in paths
        if path not in path_to_index
    ]

    assert len(missing_paths) == 0, (
        f"{len(missing_paths)} paths are missing from cached features."
    )

    return torch.tensor(
        [path_to_index[path] for path in paths],
        dtype=torch.long
    )


# 30% labelled experiment
labelled_30_indices = get_feature_indices(labelled_df)
unlabelled_30_indices = get_feature_indices(unlabelled_df)

# 20% labelled experiment
labelled_20_indices = get_feature_indices(labelled_20_df)
unlabelled_80_indices = get_feature_indices(unlabelled_80_df)


# Verify no overlap within either experiment
assert len(
    set(labelled_30_indices.tolist()) &
    set(unlabelled_30_indices.tolist())
) == 0

assert len(
    set(labelled_20_indices.tolist()) &
    set(unlabelled_80_indices.tolist())
) == 0


# Verify each experiment covers the entire training set
assert len(labelled_30_indices) + len(unlabelled_30_indices) == len(train_df)
assert len(labelled_20_indices) + len(unlabelled_80_indices) == len(train_df)


# Save aligned indices for reproducibility
torch.save(
    {
        "labelled_30": labelled_30_indices,
        "unlabelled_70": unlabelled_30_indices,
        "labelled_20": labelled_20_indices,
        "unlabelled_80": unlabelled_80_indices
    },
    FEATURE_DIR / "semi_supervised_feature_indices.pt"
)


print("========== FEATURE ALIGNMENT SUMMARY ==========")

print("30% experiment")
print("Labelled feature indices  :", len(labelled_30_indices))
print("Unlabelled feature indices:", len(unlabelled_30_indices))

print("\n20% experiment")
print("Labelled feature indices  :", len(labelled_20_indices))
print("Unlabelled feature indices:", len(unlabelled_80_indices))

print("\n========== LABEL VERIFICATION ==========")

for class_idx, class_name in enumerate(CLASS_NAMES):

    count_30 = (
        train_labels[labelled_30_indices] == class_idx
    ).sum().item()

    count_20 = (
        train_labels[labelled_20_indices] == class_idx
    ).sum().item()

    print(
        f"{DISPLAY_NAMES[class_idx]:15s} | "
        f"30% labelled: {count_30:4d} | "
        f"20% labelled: {count_20:4d}"
    )

print("\nNo labelled/unlabelled overlap detected.")
print("All cached feature labels match the original dataset.")
print("Feature indices saved successfully!")
print("Cell 11 completed successfully!")

# ==============================================================================
# CODE CELL 14


# CELL 12: Define FAM-GALNet V2 classification head

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

class FAM_GALNet_V2(nn.Module):

    def __init__(
        self,
        input_dim=384,
        num_classes=4
    ):
        super().__init__()

        self.feature_extractor = nn.Sequential(

            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.35),

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25)

        )

        self.classifier = nn.Linear(
            128,
            num_classes
        )

    def forward(self, x, return_embedding=False):

        embedding = self.feature_extractor(x)

        logits = self.classifier(embedding)

        if return_embedding:
            return logits, embedding

        return logits


# Initialize the model
model = FAM_GALNet_V2(
    input_dim=FEATURE_DIM,
    num_classes=NUM_CLASSES
).to(DEVICE)


# Prepare 30% labelled training features
labelled_30_features = train_features[labelled_30_indices]
labelled_30_labels = train_labels[labelled_30_indices]


# Create training dataset
baseline_train_dataset = TensorDataset(
    labelled_30_features,
    labelled_30_labels
)

baseline_train_loader = DataLoader(
    baseline_train_dataset,
    batch_size=64,
    shuffle=True
)


# Validation dataset
baseline_validation_dataset = TensorDataset(
    validation_features,
    validation_labels
)

baseline_validation_loader = DataLoader(
    baseline_validation_dataset,
    batch_size=128,
    shuffle=False
)


# Calculate class weights to address class imbalance
class_counts = torch.bincount(
    labelled_30_labels,
    minlength=NUM_CLASSES
).float()

class_weights = (
    class_counts.sum() /
    (NUM_CLASSES * class_counts)
)

class_weights = class_weights.to(DEVICE)


print("========== FAM-GALNET V2 ARCHITECTURE ==========")

print(model)

print("\n========== TRAINING CONFIGURATION ==========")

print("Input dimension       :", FEATURE_DIM)
print("Number of classes     :", NUM_CLASSES)
print("Training samples      :", len(baseline_train_dataset))
print("Validation samples    :", len(baseline_validation_dataset))
print("Batch size            :", 64)
print("Epochs                :", NUM_EPOCHS)
print("Learning rate         :", LEARNING_RATE)

print("\n========== CLASS WEIGHTS ==========")

for i, name in enumerate(DISPLAY_NAMES):
    print(f"{name:15s}: {class_weights[i].item():.4f}")


# Verify model output
sample_features = torch.randn(4, FEATURE_DIM).to(DEVICE)

with torch.no_grad():
    sample_logits, sample_embeddings = model(
        sample_features,
        return_embedding=True
    )

print("\n========== MODEL VALIDATION ==========")
print("Input shape     :", (4, FEATURE_DIM))
print("Logits shape    :", tuple(sample_logits.shape))
print("Embedding shape :", tuple(sample_embeddings.shape))
print("Total parameters:", sum(p.numel() for p in model.parameters()))

assert sample_logits.shape == (4, NUM_CLASSES)
assert sample_embeddings.shape == (4, 128)

print("\nCell 12 completed successfully!")

# ==============================================================================
# CODE CELL 15


# CELL 13: Train supervised FAM-GALNet V2 baseline

import copy
from sklearn.metrics import accuracy_score, f1_score

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

best_val_f1 = -1.0
best_epoch = 0

training_history = []

checkpoint_path = CHECKPOINT_DIR / "fam_galnet_v2_supervised_best.pt"


for epoch in range(NUM_EPOCHS):

    # ---------------- TRAINING ----------------
    model.train()

    total_train_loss = 0.0
    train_predictions = []
    train_targets = []

    for features, labels in baseline_train_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        logits = model(features)

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item() * labels.size(0)

        predictions = logits.argmax(dim=1)

        train_predictions.extend(predictions.cpu().tolist())
        train_targets.extend(labels.cpu().tolist())

    train_loss = total_train_loss / len(baseline_train_dataset)

    train_accuracy = accuracy_score(
        train_targets,
        train_predictions
    )

    train_f1 = f1_score(
        train_targets,
        train_predictions,
        average="macro",
        zero_division=0
    )

    # ---------------- VALIDATION ----------------
    model.eval()

    total_val_loss = 0.0
    val_predictions = []
    val_targets = []

    with torch.no_grad():

        for features, labels in baseline_validation_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(features)

            loss = criterion(logits, labels)

            total_val_loss += loss.item() * labels.size(0)

            predictions = logits.argmax(dim=1)

            val_predictions.extend(predictions.cpu().tolist())
            val_targets.extend(labels.cpu().tolist())

    val_loss = total_val_loss / len(baseline_validation_dataset)

    val_accuracy = accuracy_score(
        val_targets,
        val_predictions
    )

    val_f1 = f1_score(
        val_targets,
        val_predictions,
        average="macro",
        zero_division=0
    )

    scheduler.step(val_f1)

    # Record metrics
    training_history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "train_macro_f1": train_f1,
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_f1
    })

    print(f"\n========== EPOCH {epoch + 1}/{NUM_EPOCHS} ==========")

    print(f"Train Loss          : {train_loss:.4f}")
    print(f"Train Accuracy      : {train_accuracy * 100:.2f}%")
    print(f"Train Macro-F1      : {train_f1:.4f}")

    print(f"Validation Loss     : {val_loss:.4f}")
    print(f"Validation Accuracy : {val_accuracy * 100:.2f}%")
    print(f"Validation Macro-F1 : {val_f1:.4f}")

    print(f"Learning Rate       : {optimizer.param_groups[0]['lr']:.7f}")

    # Save best model using validation macro-F1
    if val_f1 > best_val_f1:

        best_val_f1 = val_f1
        best_epoch = epoch + 1

        torch.save(
            {
                "epoch": best_epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_macro_f1": best_val_f1,
                "validation_accuracy": val_accuracy
            },
            checkpoint_path
        )

        print("Best model checkpoint saved!")

print("\n========== TRAINING COMPLETED ==========")
print("Best epoch              :", best_epoch)
print(f"Best validation Macro-F1: {best_val_f1:.4f}")
print("Checkpoint saved to     :", checkpoint_path)

# ==============================================================================
# CODE CELL 16


# CELL 14: Detailed validation evaluation

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

# Load best checkpoint
checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

val_predictions = []
val_targets = []

with torch.inference_mode():

    for features, labels in baseline_validation_loader:

        features = features.to(DEVICE)

        logits = model(features)

        predictions = logits.argmax(dim=1)

        val_predictions.extend(
            predictions.cpu().numpy()
        )

        val_targets.extend(
            labels.numpy()
        )


# Calculate metrics
val_accuracy = accuracy_score(
    val_targets,
    val_predictions
)

val_macro_f1 = f1_score(
    val_targets,
    val_predictions,
    average="macro"
)

print("========== BEST VALIDATION RESULTS ==========")

print(f"Accuracy : {val_accuracy * 100:.2f}%")
print(f"Macro-F1 : {val_macro_f1:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    val_targets,
    val_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=DISPLAY_NAMES,
    digits=4,
    zero_division=0
)

print(report)


# Confusion matrix
cm = confusion_matrix(
    val_targets,
    val_predictions,
    labels=list(range(NUM_CLASSES))
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=DISPLAY_NAMES,
    yticklabels=DISPLAY_NAMES
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("FAM-GALNet V2 — Validation Confusion Matrix")
plt.tight_layout()
plt.show()


# Save validation results
report_dict = classification_report(
    val_targets,
    val_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=DISPLAY_NAMES,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    RESULT_DIR / "supervised_validation_report.csv"
)

np.save(
    RESULT_DIR / "supervised_validation_confusion_matrix.npy",
    cm
)

print("\nValidation report and confusion matrix saved.")
print("Cell 14 completed successfully!")

# ==============================================================================
# CODE CELL 17


# CELL 15: Detailed confusion and misclassification analysis

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Confusion matrix from Cell 14
cm = np.asarray(cm)

# Row-normalized confusion matrix
row_totals = cm.sum(axis=1, keepdims=True)

cm_normalized = np.divide(
    cm,
    row_totals,
    out=np.zeros_like(cm, dtype=float),
    where=row_totals != 0
)

print("========== MISCLASSIFICATION ANALYSIS ==========")

error_records = []

for actual_idx in range(NUM_CLASSES):

    total = cm[actual_idx].sum()
    correct = cm[actual_idx, actual_idx]
    errors = total - correct

    print(
        f"\n{DISPLAY_NAMES[actual_idx]}:"
        f"\n  Correct predictions : {correct}/{total}"
        f"\n  Incorrect predictions: {errors}"
        f"\n  Error rate           : {errors / total * 100:.2f}%"
    )

    for predicted_idx in range(NUM_CLASSES):

        if actual_idx != predicted_idx:
            count = cm[actual_idx, predicted_idx]

            if count > 0:
                error_records.append({
                    "Actual class": DISPLAY_NAMES[actual_idx],
                    "Predicted class": DISPLAY_NAMES[predicted_idx],
                    "Incorrect predictions": int(count),
                    "Percentage of actual class": (
                        count / total * 100
                    )
                })


error_df = pd.DataFrame(error_records)

if not error_df.empty:

    error_df = error_df.sort_values(
        "Incorrect predictions",
        ascending=False
    ).reset_index(drop=True)

    print("\n========== MOST FREQUENT CLASS CONFUSIONS ==========")
    print(error_df.to_string(index=False))

else:
    print("\nNo classification errors detected.")


# Visualize normalized confusion matrix
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm_normalized,
    annot=True,
    fmt=".2%",
    cmap="YlOrRd",
    xticklabels=DISPLAY_NAMES,
    yticklabels=DISPLAY_NAMES
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Normalized Validation Confusion Matrix")
plt.tight_layout()
plt.show()


# Save error analysis
error_df.to_csv(
    RESULT_DIR / "supervised_misclassification_analysis.csv",
    index=False
)

np.save(
    RESULT_DIR / "supervised_normalized_confusion_matrix.npy",
    cm_normalized
)

print("\nMisclassification analysis saved successfully!")
print("Cell 15 completed successfully!")

# ==============================================================================
# CODE CELL 18


# CELL 16: PCA visualization of learned validation embeddings

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

model.eval()

validation_embeddings = []
validation_targets = []

with torch.inference_mode():

    for features, labels in baseline_validation_loader:

        features = features.to(DEVICE)

        logits, embeddings = model(
            features,
            return_embedding=True
        )

        validation_embeddings.append(
            embeddings.cpu().numpy()
        )

        validation_targets.extend(
            labels.numpy()
        )


validation_embeddings = np.concatenate(
    validation_embeddings,
    axis=0
)

validation_targets = np.asarray(validation_targets)


# Standardize embeddings before PCA
scaler = StandardScaler()

scaled_embeddings = scaler.fit_transform(
    validation_embeddings
)

# Reduce to two principal components
pca = PCA(n_components=2)

pca_embeddings = pca.fit_transform(
    scaled_embeddings
)

explained_variance = pca.explained_variance_ratio_

print("========== PCA EMBEDDING ANALYSIS ==========")

print("Embedding shape :", validation_embeddings.shape)
print("PCA shape       :", pca_embeddings.shape)

print(
    f"PC1 variance    : {explained_variance[0] * 100:.2f}%"
)

print(
    f"PC2 variance    : {explained_variance[1] * 100:.2f}%"
)

print(
    f"Total variance  : {explained_variance.sum() * 100:.2f}%"
)


# Plot class distributions
plt.figure(figsize=(10, 7))

for class_idx, class_name in enumerate(DISPLAY_NAMES):

    mask = validation_targets == class_idx

    plt.scatter(
        pca_embeddings[mask, 0],
        pca_embeddings[mask, 1],
        label=class_name,
        alpha=0.65,
        s=22
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title(
    "FAM-GALNet V2: Validation Embedding Visualization"
)

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()


# Save embeddings and PCA coordinates
np.savez_compressed(
    RESULT_DIR / "validation_embedding_analysis.npz",
    embeddings=validation_embeddings,
    pca_embeddings=pca_embeddings,
    labels=validation_targets,
    explained_variance=explained_variance
)

print("\nEmbedding analysis saved successfully!")
print("Cell 16 completed successfully!")

# ==============================================================================
# CODE CELL 19


# CELL 17: Initialize multiple class prototypes

from sklearn.cluster import KMeans
import torch.nn.functional as F

# Restore best supervised checkpoint
checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Extract embeddings from labelled training features
labelled_embeddings = []
labelled_targets = []

with torch.inference_mode():

    for features, labels in baseline_train_loader:

        features = features.to(DEVICE)

        _, embeddings = model(
            features,
            return_embedding=True
        )

        labelled_embeddings.append(
            embeddings.cpu().numpy()
        )

        labelled_targets.extend(
            labels.numpy()
        )


labelled_embeddings = np.concatenate(
    labelled_embeddings,
    axis=0
)

labelled_targets = np.asarray(labelled_targets)

# Initialize multiple prototypes per class
PROTOTYPES_PER_CLASS = 3

prototype_list = []

print("========== PROTOTYPE INITIALIZATION ==========")

for class_idx, class_name in enumerate(DISPLAY_NAMES):

    class_embeddings = labelled_embeddings[
        labelled_targets == class_idx
    ]

    assert len(class_embeddings) >= PROTOTYPES_PER_CLASS

    kmeans = KMeans(
        n_clusters=PROTOTYPES_PER_CLASS,
        random_state=SEED,
        n_init=10
    )

    kmeans.fit(class_embeddings)

    class_prototypes = kmeans.cluster_centers_

    prototype_list.append(class_prototypes)

    print(
        f"{class_name:15s}: "
        f"{len(class_embeddings)} labelled samples, "
        f"{PROTOTYPES_PER_CLASS} prototypes"
    )


# Shape: (4, 3, 128)
prototype_array = np.stack(
    prototype_list,
    axis=0
)

prototype_tensor = torch.tensor(
    prototype_array,
    dtype=torch.float32,
    device=DEVICE
)

# Normalize prototypes
prototype_tensor = F.normalize(
    prototype_tensor,
    p=2,
    dim=-1
)

# Save prototypes
prototype_path = CHECKPOINT_DIR / "fam_galnet_v2_initial_prototypes.pt"

torch.save(
    {
        "prototypes": prototype_tensor.cpu(),
        "prototypes_per_class": PROTOTYPES_PER_CLASS,
        "embedding_dim": 128,
        "class_names": DISPLAY_NAMES
    },
    prototype_path
)

print("\n========== PROTOTYPE VERIFICATION ==========")
print("Prototype tensor shape:", tuple(prototype_tensor.shape))
print("Prototype norms:", prototype_tensor.norm(dim=-1).cpu().numpy())

assert prototype_tensor.shape == (NUM_CLASSES, PROTOTYPES_PER_CLASS, 128)

print("\nPrototypes initialized and saved successfully!")
print("Cell 17 completed successfully!")

# ==============================================================================
# CODE CELL 20


# CELL 18: Evaluate prototype-based classification

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

model.eval()

prototype_predictions = []
prototype_targets = []

with torch.inference_mode():

    for features, labels in baseline_validation_loader:

        features = features.to(DEVICE)

        # Extract learned embeddings
        _, embeddings = model(
            features,
            return_embedding=True
        )

        # Normalize embeddings
        embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1
        )

        # Cosine similarity with all prototypes
        # Shape: (batch_size, 4, 3)
        similarities = torch.einsum(
            "bd,cpd->bcp",
            embeddings,
            prototype_tensor
        )

        # Select the strongest prototype similarity per class
        # Shape: (batch_size, 4)
        class_scores = similarities.max(dim=2).values

        predictions = class_scores.argmax(dim=1)

        prototype_predictions.extend(
            predictions.cpu().numpy()
        )

        prototype_targets.extend(
            labels.numpy()
        )


prototype_predictions = np.asarray(prototype_predictions)
prototype_targets = np.asarray(prototype_targets)

# Calculate metrics
prototype_accuracy = accuracy_score(
    prototype_targets,
    prototype_predictions
)

prototype_macro_f1 = f1_score(
    prototype_targets,
    prototype_predictions,
    average="macro"
)

print("========== PROTOTYPE VALIDATION RESULTS ==========")
print(f"Accuracy  : {prototype_accuracy * 100:.2f}%")
print(f"Macro-F1  : {prototype_macro_f1:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        prototype_targets,
        prototype_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=DISPLAY_NAMES,
        digits=4,
        zero_division=0
    )
)

# Compare against supervised baseline
print("\n========== BASELINE COMPARISON ==========")

print(f"Supervised baseline accuracy : {92.78:.2f}%")
print(f"Prototype accuracy           : {prototype_accuracy * 100:.2f}%")

print(f"Supervised baseline Macro-F1 : {0.9298:.4f}")
print(f"Prototype Macro-F1           : {prototype_macro_f1:.4f}")

# Save results
prototype_cm = confusion_matrix(
    prototype_targets,
    prototype_predictions,
    labels=list(range(NUM_CLASSES))
)

np.save(
    RESULT_DIR / "prototype_validation_confusion_matrix.npy",
    prototype_cm
)

pd.DataFrame(
    classification_report(
        prototype_targets,
        prototype_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=DISPLAY_NAMES,
        output_dict=True,
        zero_division=0
    )
).transpose().to_csv(
    RESULT_DIR / "prototype_validation_report.csv"
)

print("\nPrototype validation results saved!")
print("Cell 18 completed successfully!")

# ==============================================================================
# CODE CELL 21


# CELL 19: Train FAM-GALNet V2 with prototype learning

import copy
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

# Restore the original supervised baseline
baseline_checkpoint_path = (
    CHECKPOINT_DIR / "fam_galnet_v2_supervised_best.pt"
)

checkpoint = torch.load(
    baseline_checkpoint_path,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)

# Make prototypes trainable
trainable_prototypes = nn.Parameter(
    prototype_tensor.detach().clone()
)

# Training configuration
PROTOTYPE_WEIGHT = 0.25
PROTOTYPE_TEMPERATURE = 0.10
NUM_EPOCHS = 20

optimizer = torch.optim.AdamW(
    list(model.parameters()) + [trainable_prototypes],
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

best_macro_f1 = 0.0
best_epoch = 0
best_model_state = None
best_prototype_state = None

history = []

print("========== PROTOTYPE-ASSISTED TRAINING ==========")
print("Training samples:", len(baseline_train_dataset))
print("Validation samples:", len(baseline_validation_dataset))
print("Epochs:", NUM_EPOCHS)
print("Prototype weight:", PROTOTYPE_WEIGHT)

for epoch in range(NUM_EPOCHS):

    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for features, labels in baseline_train_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        # Forward pass
        classifier_logits, embeddings = model(
            features,
            return_embedding=True
        )

        # Normalize embeddings and trainable prototypes
        normalized_embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1
        )

        normalized_prototypes = F.normalize(
            trainable_prototypes,
            p=2,
            dim=-1
        )

        # Cosine similarity: batch x classes x prototypes
        similarities = torch.einsum(
            "bd,cpd->bcp",
            normalized_embeddings,
            normalized_prototypes
        )

        # Maximum similarity for each class
        prototype_logits = (
            similarities.max(dim=2).values
            / PROTOTYPE_TEMPERATURE
        )

        # Classification loss
        classification_loss = F.cross_entropy(
            classifier_logits,
            labels,
            weight=class_weights.to(DEVICE)
        )

        # Prototype learning loss
        prototype_loss = F.cross_entropy(
            prototype_logits,
            labels,
            weight=class_weights.to(DEVICE)
        )

        # Combined objective
        loss = (
            classification_loss
            + PROTOTYPE_WEIGHT * prototype_loss
        )

        loss.backward()

        optimizer.step()

        # Keep prototypes normalized
        with torch.no_grad():
            trainable_prototypes.copy_(
                F.normalize(
                    trainable_prototypes,
                    p=2,
                    dim=-1
                )
            )

        total_loss += loss.item() * labels.size(0)

        predictions = classifier_logits.argmax(dim=1)

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += labels.size(0)

    train_loss = total_loss / total_samples
    train_accuracy = total_correct / total_samples

    # Validation
    model.eval()

    validation_predictions = []
    validation_targets = []

    with torch.inference_mode():

        for features, labels in baseline_validation_loader:

            features = features.to(DEVICE)

            classifier_logits, embeddings = model(
                features,
                return_embedding=True
            )

            normalized_embeddings = F.normalize(
                embeddings,
                p=2,
                dim=1
            )

            normalized_prototypes = F.normalize(
                trainable_prototypes,
                p=2,
                dim=-1
            )

            similarities = torch.einsum(
                "bd,cpd->bcp",
                normalized_embeddings,
                normalized_prototypes
            )

            prototype_logits = (
                similarities.max(dim=2).values
                / PROTOTYPE_TEMPERATURE
            )

            # Combined classification and prototype prediction
            combined_logits = (
                classifier_logits
                + PROTOTYPE_WEIGHT * prototype_logits
            )

            predictions = combined_logits.argmax(dim=1)

            validation_predictions.extend(
                predictions.cpu().numpy()
            )

            validation_targets.extend(
                labels.numpy()
            )

    val_accuracy = accuracy_score(
        validation_targets,
        validation_predictions
    )

    val_macro_f1 = f1_score(
        validation_targets,
        validation_predictions,
        average="macro"
    )

    scheduler.step(val_macro_f1)

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_macro_f1
    })

    print(f"\n========== EPOCH {epoch + 1}/{NUM_EPOCHS} ==========")
    print(f"Train Loss          : {train_loss:.4f}")
    print(f"Train Accuracy      : {train_accuracy * 100:.2f}%")
    print(f"Validation Accuracy : {val_accuracy * 100:.2f}%")
    print(f"Validation Macro-F1 : {val_macro_f1:.4f}")

    if val_macro_f1 > best_macro_f1:

        best_macro_f1 = val_macro_f1
        best_epoch = epoch + 1

        best_model_state = copy.deepcopy(
            model.state_dict()
        )

        best_prototype_state = (
            trainable_prototypes.detach().cpu().clone()
        )

        print("Best prototype-assisted checkpoint saved!")

# Restore best checkpoint
model.load_state_dict(best_model_state)

trainable_prototypes.data.copy_(
    best_prototype_state.to(DEVICE)
)

# Save model and prototypes together
prototype_training_path = (
    CHECKPOINT_DIR / "fam_galnet_v2_prototype_best.pt"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "prototypes": best_prototype_state,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_macro_f1,
        "prototype_weight": PROTOTYPE_WEIGHT,
        "prototype_temperature": PROTOTYPE_TEMPERATURE,
        "history": history
    },
    prototype_training_path
)

pd.DataFrame(history).to_csv(
    RESULT_DIR / "prototype_training_history.csv",
    index=False
)

print("\n========== TRAINING COMPLETED ==========")
print("Best epoch:", best_epoch)
print(f"Best validation Macro-F1: {best_macro_f1:.4f}")
print("Checkpoint:", prototype_training_path)

# ==============================================================================
# CODE CELL 22


# CELL 20: Detailed evaluation of the best prototype-assisted model

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

# Load best checkpoint
checkpoint = torch.load(
    CHECKPOINT_DIR / "fam_galnet_v2_prototype_best.pt",
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

best_prototypes = F.normalize(
    checkpoint["prototypes"].to(DEVICE),
    p=2,
    dim=-1
)

prototype_weight = checkpoint["prototype_weight"]
temperature = checkpoint["prototype_temperature"]

all_predictions = []
all_targets = []
all_probabilities = []

# Validation inference
with torch.inference_mode():

    for features, labels in baseline_validation_loader:

        features = features.to(DEVICE)

        classifier_logits, embeddings = model(
            features,
            return_embedding=True
        )

        normalized_embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1
        )

        similarities = torch.einsum(
            "bd,cpd->bcp",
            normalized_embeddings,
            best_prototypes
        )

        prototype_logits = (
            similarities.max(dim=2).values / temperature
        )

        combined_logits = (
            classifier_logits
            + prototype_weight * prototype_logits
        )

        probabilities = torch.softmax(
            combined_logits,
            dim=1
        )

        predictions = combined_logits.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_targets.extend(
            labels.numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


all_predictions = np.asarray(all_predictions)
all_targets = np.asarray(all_targets)
all_probabilities = np.asarray(all_probabilities)

# Calculate metrics
val_accuracy = accuracy_score(
    all_targets,
    all_predictions
)

val_macro_f1 = f1_score(
    all_targets,
    all_predictions,
    average="macro"
)

print("========== BEST MODEL VALIDATION RESULTS ==========")
print(f"Best epoch          : {checkpoint['best_epoch']}")
print(f"Validation accuracy : {val_accuracy * 100:.2f}%")
print(f"Validation Macro-F1 : {val_macro_f1:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    all_targets,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=DISPLAY_NAMES,
    digits=4,
    zero_division=0
)

print(report)

# Confusion matrix
cm_prototype = confusion_matrix(
    all_targets,
    all_predictions,
    labels=list(range(NUM_CLASSES))
)

print("\n========== CONFUSION MATRIX ==========")
print(cm_prototype)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(8, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm_prototype,
    display_labels=DISPLAY_NAMES
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

plt.title("Prototype-Assisted Model - Validation Confusion Matrix")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "prototype_assisted_validation_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save detailed metrics
report_dict = classification_report(
    all_targets,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=DISPLAY_NAMES,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    RESULT_DIR / "prototype_assisted_validation_report.csv"
)

np.save(
    RESULT_DIR / "prototype_assisted_validation_predictions.npy",
    all_predictions
)

np.save(
    RESULT_DIR / "prototype_assisted_validation_probabilities.npy",
    all_probabilities
)

print("\nValidation evaluation saved successfully!")
print("Cell 20 completed successfully!")

# ==============================================================================
# CODE CELL 23


# CELL 21: Semi-supervised teacher-student training with prototypes

import copy
import math
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

# --------------------------------------------------
# 1. Restore the best prototype-assisted checkpoint
# --------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT_DIR / "fam_galnet_v2_prototype_best.pt",
    map_location=DEVICE,
    weights_only=False
)

student = FAM_GALNet_V2().to(DEVICE)
student.load_state_dict(checkpoint["model_state_dict"])

student_prototypes = nn.Parameter(
    checkpoint["prototypes"].to(DEVICE).clone()
)

# Teacher starts as an exact copy of the student
teacher = copy.deepcopy(student).to(DEVICE)
teacher.eval()

teacher_prototypes = (
    checkpoint["prototypes"].to(DEVICE).clone()
)

for parameter in teacher.parameters():
    parameter.requires_grad = False

# --------------------------------------------------
# 2. Prepare labelled and unlabelled feature datasets
# --------------------------------------------------

labelled_features = train_features[labelled_30_indices]
labelled_targets = train_labels[labelled_30_indices]

unlabelled_features = train_features[unlabelled_30_indices]

semi_labelled_dataset = TensorDataset(
    labelled_features,
    labelled_targets
)

semi_unlabelled_dataset = TensorDataset(
    unlabelled_features
)

semi_labelled_loader = DataLoader(
    semi_labelled_dataset,
    batch_size=64,
    shuffle=True
)

semi_unlabelled_loader = DataLoader(
    semi_unlabelled_dataset,
    batch_size=64,
    shuffle=True
)

print("========== SEMI-SUPERVISED DATA ==========")
print("Labelled samples  :", len(semi_labelled_dataset))
print("Unlabelled samples:", len(semi_unlabelled_dataset))

# --------------------------------------------------
# 3. Training configuration
# --------------------------------------------------

NUM_EPOCHS = 20
CONFIDENCE_THRESHOLD = 0.90
EMA_DECAY = 0.99
UNSUPERVISED_WEIGHT = 1.0
PROTOTYPE_WEIGHT = 0.25
PROTOTYPE_TEMPERATURE = 0.10

optimizer = torch.optim.AdamW(
    list(student.parameters()) + [student_prototypes],
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

best_semi_f1 = 0.0
best_semi_epoch = 0
semi_history = []

# --------------------------------------------------
# 4. Helper functions
# --------------------------------------------------

def get_combined_logits(model, prototypes, features):

    logits, embeddings = model(
        features,
        return_embedding=True
    )

    embeddings = F.normalize(
        embeddings,
        p=2,
        dim=1
    )

    prototypes = F.normalize(
        prototypes,
        p=2,
        dim=-1
    )

    similarities = torch.einsum(
        "bd,cpd->bcp",
        embeddings,
        prototypes
    )

    prototype_logits = (
        similarities.max(dim=2).values
        / PROTOTYPE_TEMPERATURE
    )

    return logits + PROTOTYPE_WEIGHT * prototype_logits


def augment_features(features):

    # Mild feature-level perturbation
    noise = torch.randn_like(features) * 0.02

    augmented = features + noise

    # Randomly drop a small fraction of feature dimensions
    keep_mask = (
        torch.rand_like(augmented) > 0.05
    ).float()

    return augmented * keep_mask / 0.95


def update_teacher(student, teacher,
                   student_prototypes, teacher_prototypes):

    with torch.no_grad():

        for teacher_param, student_param in zip(
            teacher.parameters(),
            student.parameters()
        ):

            teacher_param.data.mul_(EMA_DECAY).add_(
                student_param.data,
                alpha=1.0 - EMA_DECAY
            )

        teacher_prototypes.mul_(EMA_DECAY).add_(
            student_prototypes.detach(),
            alpha=1.0 - EMA_DECAY
        )

        teacher_prototypes.copy_(
            F.normalize(
                teacher_prototypes,
                p=2,
                dim=-1
            )
        )


# --------------------------------------------------
# 5. Semi-supervised training
# --------------------------------------------------

print("\n========== TEACHER-STUDENT TRAINING ==========")

for epoch in range(NUM_EPOCHS):

    student.train()
    teacher.eval()

    labelled_iterator = iter(semi_labelled_loader)
    unlabelled_iterator = iter(semi_unlabelled_loader)

    total_loss = 0.0
    total_supervised_loss = 0.0
    total_unsupervised_loss = 0.0
    total_prototype_loss = 0.0

    total_correct = 0
    total_samples = 0

    accepted_pseudo_labels = 0
    total_unlabelled_seen = 0

    # Gradually increase unsupervised contribution
    ramp_up = min(1.0, (epoch + 1) / 5.0)

    current_unsup_weight = (
        UNSUPERVISED_WEIGHT * ramp_up
    )

    for _ in range(len(semi_labelled_loader)):

        try:
            labelled_x, labelled_y = next(labelled_iterator)
        except StopIteration:
            labelled_iterator = iter(semi_labelled_loader)
            labelled_x, labelled_y = next(labelled_iterator)

        try:
            (unlabelled_x,) = next(unlabelled_iterator)
        except StopIteration:
            unlabelled_iterator = iter(semi_unlabelled_loader)
            (unlabelled_x,) = next(unlabelled_iterator)

        labelled_x = labelled_x.to(DEVICE)
        labelled_y = labelled_y.to(DEVICE)
        unlabelled_x = unlabelled_x.to(DEVICE)

        optimizer.zero_grad()

        # ------------------------------------------
        # Student supervised learning
        # ------------------------------------------

        labelled_logits = get_combined_logits(
            student,
            student_prototypes,
            labelled_x
        )

        supervised_loss = F.cross_entropy(
            labelled_logits,
            labelled_y,
            weight=class_weights.to(DEVICE)
        )

        # ------------------------------------------
        # Prototype loss
        # ------------------------------------------

        _, labelled_embeddings = student(
            labelled_x,
            return_embedding=True
        )

        normalized_embeddings = F.normalize(
            labelled_embeddings,
            p=2,
            dim=1
        )

        normalized_prototypes = F.normalize(
            student_prototypes,
            p=2,
            dim=-1
        )

        prototype_similarities = torch.einsum(
            "bd,cpd->bcp",
            normalized_embeddings,
            normalized_prototypes
        )

        prototype_logits = (
            prototype_similarities.max(dim=2).values
            / PROTOTYPE_TEMPERATURE
        )

        prototype_loss = F.cross_entropy(
            prototype_logits,
            labelled_y,
            weight=class_weights.to(DEVICE)
        )

        # ------------------------------------------
        # Teacher pseudo-label generation
        # ------------------------------------------

        with torch.no_grad():

            teacher_logits = get_combined_logits(
                teacher,
                teacher_prototypes,
                unlabelled_x
            )

            teacher_probabilities = torch.softmax(
                teacher_logits,
                dim=1
            )

            confidence, pseudo_labels = (
                teacher_probabilities.max(dim=1)
            )

            confident_mask = (
                confidence >= CONFIDENCE_THRESHOLD
            )

        # ------------------------------------------
        # Student consistency learning
        # ------------------------------------------

        augmented_unlabelled = augment_features(
            unlabelled_x
        )

        student_unlabelled_logits = get_combined_logits(
            student,
            student_prototypes,
            augmented_unlabelled
        )

        if confident_mask.any():

            unsupervised_loss = F.cross_entropy(
                student_unlabelled_logits[confident_mask],
                pseudo_labels[confident_mask]
            )

        else:

            unsupervised_loss = (
                student_unlabelled_logits.sum() * 0.0
            )

        # ------------------------------------------
        # Combined loss
        # ------------------------------------------

        loss = (
            supervised_loss
            + PROTOTYPE_WEIGHT * prototype_loss
            + current_unsup_weight * unsupervised_loss
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            list(student.parameters()) + [student_prototypes],
            max_norm=5.0
        )

        optimizer.step()

        with torch.no_grad():

            student_prototypes.copy_(
                F.normalize(
                    student_prototypes,
                    p=2,
                    dim=-1
                )
            )

        update_teacher(
            student,
            teacher,
            student_prototypes,
            teacher_prototypes
        )

        # ------------------------------------------
        # Training statistics
        # ------------------------------------------

        batch_size = labelled_y.size(0)

        total_loss += loss.item() * batch_size
        total_supervised_loss += supervised_loss.item() * batch_size
        total_unsupervised_loss += unsupervised_loss.item() * batch_size
        total_prototype_loss += prototype_loss.item() * batch_size

        predictions = labelled_logits.argmax(dim=1)

        total_correct += (
            predictions == labelled_y
        ).sum().item()

        total_samples += batch_size

        accepted_pseudo_labels += confident_mask.sum().item()
        total_unlabelled_seen += len(unlabelled_x)

    # ----------------------------------------------
    # Validation using EMA teacher
    # ----------------------------------------------

    teacher.eval()

    validation_predictions = []
    validation_targets = []

    with torch.inference_mode():

        for features, labels in baseline_validation_loader:

            features = features.to(DEVICE)

            logits = get_combined_logits(
                teacher,
                teacher_prototypes,
                features
            )

            predictions = logits.argmax(dim=1)

            validation_predictions.extend(
                predictions.cpu().numpy()
            )

            validation_targets.extend(
                labels.numpy()
            )

    val_accuracy = accuracy_score(
        validation_targets,
        validation_predictions
    )

    val_macro_f1 = f1_score(
        validation_targets,
        validation_predictions,
        average="macro"
    )

    scheduler.step(val_macro_f1)

    train_accuracy = total_correct / total_samples
    pseudo_ratio = (
        accepted_pseudo_labels / total_unlabelled_seen
        if total_unlabelled_seen else 0.0
    )

    epoch_results = {
        "epoch": epoch + 1,
        "train_loss": total_loss / total_samples,
        "supervised_loss": total_supervised_loss / total_samples,
        "unsupervised_loss": total_unsupervised_loss / total_samples,
        "prototype_loss": total_prototype_loss / total_samples,
        "train_accuracy": train_accuracy,
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_macro_f1,
        "pseudo_label_ratio": pseudo_ratio
    }

    semi_history.append(epoch_results)

    print(f"\n========== EPOCH {epoch + 1}/{NUM_EPOCHS} ==========")
    print(f"Train Loss          : {epoch_results['train_loss']:.4f}")
    print(f"Supervised Loss     : {epoch_results['supervised_loss']:.4f}")
    print(f"Unsupervised Loss   : {epoch_results['unsupervised_loss']:.4f}")
    print(f"Prototype Loss      : {epoch_results['prototype_loss']:.4f}")
    print(f"Train Accuracy      : {train_accuracy * 100:.2f}%")
    print(f"Pseudo-label Ratio  : {pseudo_ratio * 100:.2f}%")
    print(f"Validation Accuracy : {val_accuracy * 100:.2f}%")
    print(f"Validation Macro-F1 : {val_macro_f1:.4f}")

    if val_macro_f1 > best_semi_f1:

        best_semi_f1 = val_macro_f1
        best_semi_epoch = epoch + 1

        torch.save(
            {
                "student_state_dict": student.state_dict(),
                "teacher_state_dict": teacher.state_dict(),
                "student_prototypes": student_prototypes.detach().cpu(),
                "teacher_prototypes": teacher_prototypes.detach().cpu(),
                "best_epoch": best_semi_epoch,
                "best_validation_macro_f1": best_semi_f1,
                "history": semi_history,
                "confidence_threshold": CONFIDENCE_THRESHOLD,
                "ema_decay": EMA_DECAY
            },
            CHECKPOINT_DIR / "fam_galnet_v2_semisupervised_best.pt"
        )

        print("Best semi-supervised checkpoint saved!")

# Save training history
pd.DataFrame(semi_history).to_csv(
    RESULT_DIR / "semisupervised_training_history.csv",
    index=False
)

print("\n========== SEMI-SUPERVISED TRAINING COMPLETED ==========")
print("Best epoch:", best_semi_epoch)
print(f"Best validation Macro-F1: {best_semi_f1:.4f}")
print("Checkpoint saved successfully!")

# ==============================================================================
# CODE CELL 24


# CELL 22: Detailed evaluation of the best semi-supervised teacher

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

# Load best semi-supervised checkpoint
checkpoint = torch.load(
    CHECKPOINT_DIR / "fam_galnet_v2_semisupervised_best.pt",
    map_location=DEVICE,
    weights_only=False
)

# Recreate and restore EMA teacher
best_teacher = FAM_GALNet_V2().to(DEVICE)

best_teacher.load_state_dict(
    checkpoint["teacher_state_dict"]
)

best_teacher.eval()

best_teacher_prototypes = F.normalize(
    checkpoint["teacher_prototypes"].to(DEVICE),
    p=2,
    dim=-1
)

all_predictions = []
all_targets = []
all_probabilities = []

# Validation evaluation
with torch.inference_mode():

    for features, labels in baseline_validation_loader:

        features = features.to(DEVICE)

        logits, embeddings = best_teacher(
            features,
            return_embedding=True
        )

        embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1
        )

        similarities = torch.einsum(
            "bd,cpd->bcp",
            embeddings,
            best_teacher_prototypes
        )

        prototype_logits = (
            similarities.max(dim=2).values
            / PROTOTYPE_TEMPERATURE
        )

        combined_logits = (
            logits + PROTOTYPE_WEIGHT * prototype_logits
        )

        probabilities = torch.softmax(
            combined_logits,
            dim=1
        )

        predictions = combined_logits.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_targets.extend(
            labels.numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )


all_predictions = np.asarray(all_predictions)
all_targets = np.asarray(all_targets)
all_probabilities = np.asarray(all_probabilities)

# Calculate metrics
semi_accuracy = accuracy_score(
    all_targets,
    all_predictions
)

semi_macro_f1 = f1_score(
    all_targets,
    all_predictions,
    average="macro"
)

print("========== BEST SEMI-SUPERVISED RESULTS ==========")
print("Best epoch:", checkpoint["best_epoch"])
print(f"Validation Accuracy : {semi_accuracy * 100:.2f}%")
print(f"Validation Macro-F1 : {semi_macro_f1:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        all_targets,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=DISPLAY_NAMES,
        digits=4,
        zero_division=0
    )
)

# Confusion matrix
semi_cm = confusion_matrix(
    all_targets,
    all_predictions,
    labels=list(range(NUM_CLASSES))
)

print("\n========== CONFUSION MATRIX ==========")
print(semi_cm)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(8, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=semi_cm,
    display_labels=DISPLAY_NAMES
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

plt.title("Semi-Supervised Teacher - Validation Confusion Matrix")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "semisupervised_validation_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save classification report
semi_report = classification_report(
    all_targets,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=DISPLAY_NAMES,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(semi_report).transpose().to_csv(
    RESULT_DIR / "semisupervised_validation_report.csv"
)

np.save(
    RESULT_DIR / "semisupervised_validation_predictions.npy",
    all_predictions
)

np.save(
    RESULT_DIR / "semisupervised_validation_probabilities.npy",
    all_probabilities
)

print("\nSemi-supervised evaluation saved successfully!")
print("Cell 22 completed successfully!")

# ==============================================================================
# CODE CELL 25


# CELL 23: Train supervised baseline using only 20% labelled data

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
import copy

# --------------------------------------------------
# 1. Prepare 20% labelled training data
# --------------------------------------------------

labelled_20_features = train_features[labelled_20_indices]
labelled_20_targets = train_labels[labelled_20_indices]

unlabelled_80_features = train_features[unlabelled_80_indices]

train_20_dataset = TensorDataset(
    labelled_20_features,
    labelled_20_targets
)

train_20_loader = DataLoader(
    train_20_dataset,
    batch_size=64,
    shuffle=True
)

print("========== 20% LABELLED EXPERIMENT ==========")
print("Labelled samples  :", len(labelled_20_dataset) if 'labelled_20_dataset' in globals() else len(train_20_dataset))
print("Unlabelled samples:", len(unlabelled_80_features))

# --------------------------------------------------
# 2. Calculate class weights using only 20% labels
# --------------------------------------------------

class_counts_20 = torch.bincount(
    labelled_20_targets,
    minlength=NUM_CLASSES
).float()

class_weights_20 = (
    class_counts_20.sum() /
    (NUM_CLASSES * class_counts_20)
)

class_weights_20 = class_weights_20.to(DEVICE)

print("\nClass counts:", class_counts_20.tolist())
print("Class weights:", class_weights_20.cpu().tolist())

# --------------------------------------------------
# 3. Initialize a completely fresh model
# --------------------------------------------------

model_20 = FAM_GALNet_V2().to(DEVICE)

criterion_20 = nn.CrossEntropyLoss(
    weight=class_weights_20
)

optimizer_20 = torch.optim.AdamW(
    model_20.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler_20 = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer_20,
    mode="max",
    factor=0.5,
    patience=3
)

best_20_f1 = 0.0
best_20_epoch = 0
history_20 = []

# --------------------------------------------------
# 4. Train for 20 epochs
# --------------------------------------------------

print("\n========== SUPERVISED 20% TRAINING ==========")

for epoch in range(NUM_EPOCHS):

    model_20.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for features, labels in train_20_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer_20.zero_grad()

        logits = model_20(features)

        loss = criterion_20(logits, labels)

        loss.backward()
        optimizer_20.step()

        total_loss += loss.item() * labels.size(0)

        predictions = logits.argmax(dim=1)

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += labels.size(0)

    train_loss = total_loss / total_samples
    train_accuracy = total_correct / total_samples

    # Validation
    model_20.eval()

    val_predictions = []
    val_targets = []

    with torch.inference_mode():

        for features, labels in baseline_validation_loader:

            features = features.to(DEVICE)

            logits = model_20(features)

            predictions = logits.argmax(dim=1)

            val_predictions.extend(
                predictions.cpu().numpy()
            )

            val_targets.extend(
                labels.numpy()
            )

    val_accuracy = accuracy_score(
        val_targets,
        val_predictions
    )

    val_macro_f1 = f1_score(
        val_targets,
        val_predictions,
        average="macro"
    )

    scheduler_20.step(val_macro_f1)

    history_20.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_macro_f1
    })

    print(f"\n========== EPOCH {epoch + 1}/{NUM_EPOCHS} ==========")
    print(f"Train Loss          : {train_loss:.4f}")
    print(f"Train Accuracy      : {train_accuracy * 100:.2f}%")
    print(f"Validation Accuracy : {val_accuracy * 100:.2f}%")
    print(f"Validation Macro-F1 : {val_macro_f1:.4f}")

    if val_macro_f1 > best_20_f1:

        best_20_f1 = val_macro_f1
        best_20_epoch = epoch + 1

        torch.save(
            {
                "model_state_dict": model_20.state_dict(),
                "best_epoch": best_20_epoch,
                "best_validation_macro_f1": best_20_f1,
                "class_weights": class_weights_20.cpu(),
                "class_counts": class_counts_20
            },
            CHECKPOINT_DIR / "fam_galnet_v2_supervised_20pct_best.pt"
        )

        print("Best 20% supervised checkpoint saved!")

# Save training history
pd.DataFrame(history_20).to_csv(
    RESULT_DIR / "supervised_20pct_training_history.csv",
    index=False
)

print("\n========== 20% SUPERVISED TRAINING COMPLETED ==========")
print("Best epoch:", best_20_epoch)
print(f"Best validation Macro-F1: {best_20_f1:.4f}")
print("Checkpoint saved successfully!")

# ==============================================================================
# CODE CELL 26


# CELL 24: Detailed evaluation of the 20% supervised baseline

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# Load best checkpoint
checkpoint_path = CHECKPOINT_DIR / "fam_galnet_v2_supervised_20pct_best.pt"

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=False
)

model_20.load_state_dict(checkpoint["model_state_dict"])
model_20.eval()

all_predictions = []
all_targets = []

with torch.no_grad():
    for features, labels in baseline_validation_loader:
        features = features.to(DEVICE)

        logits = model_20(features)
        predictions = torch.argmax(logits, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_targets.extend(labels.numpy())

all_predictions = np.array(all_predictions)
all_targets = np.array(all_targets)

# Calculate metrics
accuracy = accuracy_score(all_targets, all_predictions)
macro_f1 = f1_score(
    all_targets,
    all_predictions,
    average="macro"
)

print("========== 20% SUPERVISED VALIDATION RESULTS ==========")
print("Checkpoint keys:", list(checkpoint.keys()))
print("Best checkpoint epoch:", checkpoint.get("epoch", "Not stored"))

print(f"Validation Accuracy : {accuracy * 100:.2f}%")
print(f"Validation Macro-F1 : {macro_f1:.4f}")

# Classification report
print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        all_targets,
        all_predictions,
        target_names=DISPLAY_NAMES,
        zero_division=0
    )
)

report = classification_report(
    all_targets,
    all_predictions,
    target_names=DISPLAY_NAMES,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    RESULT_DIR / "supervised_20pct_validation_report.csv"
)

# Confusion matrix
cm = confusion_matrix(all_targets, all_predictions)

print("\n========== CONFUSION MATRIX ==========")

print(pd.DataFrame(
    cm,
    index=[f"Actual {name}" for name in DISPLAY_NAMES],
    columns=[f"Predicted {name}" for name in DISPLAY_NAMES]
))

pd.DataFrame(
    cm,
    index=DISPLAY_NAMES,
    columns=DISPLAY_NAMES
).to_csv(
    RESULT_DIR / "supervised_20pct_validation_confusion_matrix.csv"
)

print("\nEvaluation reports saved successfully!")

# ==============================================================================
# CODE CELL 27


# CELL 25: Initialize class prototypes using 20% labelled data

import torch
import numpy as np
from sklearn.cluster import KMeans

model_20.eval()

# Extract embeddings from the 20% labelled training samples
labelled_20_embeddings = []

with torch.no_grad():
    for start in range(0, len(labelled_20_features), 128):
        batch = labelled_20_features[start:start + 128].to(DEVICE)

        logits, embeddings = model_20(
            batch,
            return_embedding=True
        )

        labelled_20_embeddings.append(
            embeddings.cpu()
        )

labelled_20_embeddings = torch.cat(
    labelled_20_embeddings,
    dim=0
)

print("Embedding shape:", labelled_20_embeddings.shape)

# Initialize prototypes
NUM_PROTOTYPES = 3

prototypes_20 = torch.zeros(
    NUM_CLASSES,
    NUM_PROTOTYPES,
    labelled_20_embeddings.shape[1]
)

print("\n========== 20% PROTOTYPE INITIALIZATION ==========")

for class_idx in range(NUM_CLASSES):

    class_mask = labelled_20_targets == class_idx

    class_embeddings = labelled_20_embeddings[
        class_mask
    ].numpy()

    print(
        f"{DISPLAY_NAMES[class_idx]}: "
        f"{len(class_embeddings)} labelled images"
    )

    kmeans = KMeans(
        n_clusters=NUM_PROTOTYPES,
        random_state=SEED,
        n_init=10
    )

    kmeans.fit(class_embeddings)

    prototypes_20[class_idx] = torch.tensor(
        kmeans.cluster_centers_,
        dtype=torch.float32
    )

# Normalize prototypes
prototypes_20 = torch.nn.functional.normalize(
    prototypes_20,
    p=2,
    dim=-1
)

print("\nPrototype tensor shape:", prototypes_20.shape)

# Save prototypes
prototype_path = (
    CHECKPOINT_DIR / "fam_galnet_v2_20pct_initial_prototypes.pt"
)

torch.save(
    {
        "prototypes": prototypes_20,
        "num_prototypes": NUM_PROTOTYPES,
        "num_classes": NUM_CLASSES
    },
    prototype_path
)

print("20% prototypes saved successfully!")
print("Path:", prototype_path)

# ==============================================================================
# CODE CELL 28


# CELL 26: Evaluate 20% prototype-only classifier

import torch
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load saved prototypes
prototype_checkpoint = torch.load(
    CHECKPOINT_DIR / "fam_galnet_v2_20pct_initial_prototypes.pt",
    map_location="cpu",
    weights_only=False
)

prototypes_20 = prototype_checkpoint["prototypes"].to(DEVICE)

# Extract validation embeddings
model_20.eval()

validation_embeddings_20 = []
validation_targets_20 = []

with torch.no_grad():
    for features, labels in baseline_validation_loader:

        features = features.to(DEVICE)

        logits, embeddings = model_20(
            features,
            return_embedding=True
        )

        validation_embeddings_20.append(
            embeddings.cpu()
        )

        validation_targets_20.extend(
            labels.numpy()
        )

validation_embeddings_20 = torch.cat(
    validation_embeddings_20,
    dim=0
)

validation_targets_20 = np.array(
    validation_targets_20
)

# Normalize validation embeddings
validation_embeddings_20 = torch.nn.functional.normalize(
    validation_embeddings_20.to(DEVICE),
    p=2,
    dim=1
)

# Normalize prototypes
prototypes_20 = torch.nn.functional.normalize(
    prototypes_20,
    p=2,
    dim=-1
)

# Calculate cosine similarities
# Shape: [validation samples, classes, prototypes]
similarities = torch.einsum(
    "bd,cpd->bcp",
    validation_embeddings_20,
    prototypes_20
)

# Maximum similarity among the 3 prototypes per class
class_scores = similarities.max(dim=2).values

# Predict class with highest similarity
prototype_predictions_20 = torch.argmax(
    class_scores,
    dim=1
).cpu().numpy()

# Calculate metrics
prototype_accuracy_20 = accuracy_score(
    validation_targets_20,
    prototype_predictions_20
)

prototype_macro_f1_20 = f1_score(
    validation_targets_20,
    prototype_predictions_20,
    average="macro"
)

print("========== 20% PROTOTYPE-ONLY RESULTS ==========")

print(
    f"Validation Accuracy : "
    f"{prototype_accuracy_20 * 100:.2f}%"
)

print(
    f"Validation Macro-F1 : "
    f"{prototype_macro_f1_20:.4f}"
)

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        validation_targets_20,
        prototype_predictions_20,
        target_names=DISPLAY_NAMES,
        zero_division=0
    )
)

# Confusion matrix
cm_20_prototype = confusion_matrix(
    validation_targets_20,
    prototype_predictions_20
)

print("\n========== CONFUSION MATRIX ==========")

print(
    pd.DataFrame(
        cm_20_prototype,
        index=[f"Actual {name}" for name in DISPLAY_NAMES],
        columns=[f"Predicted {name}" for name in DISPLAY_NAMES]
    )
)

# Save results
pd.DataFrame(
    classification_report(
        validation_targets_20,
        prototype_predictions_20,
        target_names=DISPLAY_NAMES,
        output_dict=True,
        zero_division=0
    )
).transpose().to_csv(
    RESULT_DIR / "prototype_only_20pct_validation_report.csv"
)

pd.DataFrame(
    cm_20_prototype,
    index=DISPLAY_NAMES,
    columns=DISPLAY_NAMES
).to_csv(
    RESULT_DIR / "prototype_only_20pct_validation_confusion_matrix.csv"
)

print("\nPrototype-only evaluation saved successfully!")

# ==============================================================================
# CODE CELL 29


# CELL 27: 20% Labelled Prototype-Assisted Training

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score
from tqdm.auto import tqdm

# Reproducibility
torch.manual_seed(SEED)
np.random.seed(SEED)

# Load initialized prototypes
prototype_checkpoint = torch.load(
    CHECKPOINT_DIR / "fam_galnet_v2_20pct_initial_prototypes.pt",
    map_location="cpu",
    weights_only=False
)

prototypes_20 = prototype_checkpoint["prototypes"].to(DEVICE)

# Initialize a fresh model using the 20% supervised baseline weights
# This makes the comparison easier to interpret.
model_20_proto = FAM_GALNet_V2().to(DEVICE)

model_20_proto.load_state_dict(
    torch.load(
        CHECKPOINT_DIR / "fam_galnet_v2_supervised_20pct_best.pt",
        map_location=DEVICE,
        weights_only=False
    )["model_state_dict"]
)

# Loss functions
criterion = nn.CrossEntropyLoss(
    weight=class_weights_20.to(DEVICE)
)

PROTOTYPE_LOSS_WEIGHT = 0.25
PROTOTYPE_TEMPERATURE = 0.10

optimizer = torch.optim.AdamW(
    model_20_proto.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

best_macro_f1_20_proto = 0.0
best_epoch_20_proto = 0
history_20_proto = []

checkpoint_path = (
    CHECKPOINT_DIR / "fam_galnet_v2_prototype_20pct_best.pt"
)

print("Starting 20% prototype-assisted training...")

for epoch in range(NUM_EPOCHS):

    # ---------------- TRAINING ----------------
    model_20_proto.train()

    running_loss = 0.0
    running_ce_loss = 0.0
    running_proto_loss = 0.0

    train_predictions = []
    train_targets = []

    for features, labels in tqdm(
        train_20_loader,
        desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}"
    ):

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        logits, embeddings = model_20_proto(
            features,
            return_embedding=True
        )

        # Standard supervised classification loss
        classification_loss = criterion(logits, labels)

        # Normalize embeddings and prototypes
        normalized_embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1
        )

        normalized_prototypes = F.normalize(
            prototypes_20,
            p=2,
            dim=-1
        )

        # Cosine similarity for each class and prototype
        similarities = torch.einsum(
            "bd,cpd->bcp",
            normalized_embeddings,
            normalized_prototypes
        )

        # Select the best matching prototype per class
        prototype_logits = similarities.max(dim=2).values

        prototype_logits = (
            prototype_logits / PROTOTYPE_TEMPERATURE
        )

        # Prototype classification loss
        prototype_loss = criterion(
            prototype_logits,
            labels
        )

        # Combined objective
        loss = (
            classification_loss
            + PROTOTYPE_LOSS_WEIGHT * prototype_loss
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model_20_proto.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        running_loss += loss.item()
        running_ce_loss += classification_loss.item()
        running_proto_loss += prototype_loss.item()

        predictions = torch.argmax(logits, dim=1)

        train_predictions.extend(
            predictions.detach().cpu().numpy()
        )

        train_targets.extend(
            labels.detach().cpu().numpy()
        )

    train_loss = running_loss / len(train_20_loader)
    train_ce = running_ce_loss / len(train_20_loader)
    train_proto = running_proto_loss / len(train_20_loader)

    train_accuracy = accuracy_score(
        train_targets,
        train_predictions
    )

    # ---------------- VALIDATION ----------------
    model_20_proto.eval()

    validation_predictions = []
    validation_targets = []
    validation_loss_total = 0.0

    with torch.no_grad():

        for features, labels in baseline_validation_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            logits, embeddings = model_20_proto(
                features,
                return_embedding=True
            )

            loss = criterion(logits, labels)

            validation_loss_total += loss.item()

            predictions = torch.argmax(logits, dim=1)

            validation_predictions.extend(
                predictions.cpu().numpy()
            )

            validation_targets.extend(
                labels.cpu().numpy()
            )

    validation_loss = (
        validation_loss_total /
        len(baseline_validation_loader)
    )

    validation_accuracy = accuracy_score(
        validation_targets,
        validation_predictions
    )

    validation_macro_f1 = f1_score(
        validation_targets,
        validation_predictions,
        average="macro"
    )

    scheduler.step(validation_macro_f1)

    current_lr = optimizer.param_groups[0]["lr"]

    print(f"\n========== EPOCH {epoch + 1}/{NUM_EPOCHS} ==========")
    print(f"Train Loss          : {train_loss:.4f}")
    print(f"Classification Loss : {train_ce:.4f}")
    print(f"Prototype Loss      : {train_proto:.4f}")
    print(f"Train Accuracy      : {train_accuracy * 100:.2f}%")
    print(f"Validation Loss     : {validation_loss:.4f}")
    print(f"Validation Accuracy : {validation_accuracy * 100:.2f}%")
    print(f"Validation Macro-F1 : {validation_macro_f1:.4f}")
    print(f"Learning Rate       : {current_lr:.7f}")

    history_20_proto.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "classification_loss": train_ce,
        "prototype_loss": train_proto,
        "train_accuracy": train_accuracy,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "validation_macro_f1": validation_macro_f1,
        "learning_rate": current_lr
    })

    # Save best model using validation Macro-F1
    if validation_macro_f1 > best_macro_f1_20_proto:

        best_macro_f1_20_proto = validation_macro_f1
        best_epoch_20_proto = epoch + 1

        torch.save(
            {
                "model_state_dict": model_20_proto.state_dict(),
                "best_epoch": best_epoch_20_proto,
                "best_validation_macro_f1": best_macro_f1_20_proto,
                "class_weights": class_weights_20.cpu(),
                "class_counts": class_counts_20.cpu(),
                "prototype_loss_weight": PROTOTYPE_LOSS_WEIGHT,
                "prototype_temperature": PROTOTYPE_TEMPERATURE
            },
            checkpoint_path
        )

        print("Best prototype-assisted checkpoint saved!")

# Save training history
history_df = pd.DataFrame(history_20_proto)

history_df.to_csv(
    RESULT_DIR / "prototype_assisted_20pct_training_history.csv",
    index=False
)

print("\n========== 20% PROTOTYPE-ASSISTED TRAINING COMPLETED ==========")
print("Best epoch:", best_epoch_20_proto)
print(f"Best validation Macro-F1: {best_macro_f1_20_proto:.4f}")
print("Checkpoint saved:", checkpoint_path)

# ==============================================================================
# CODE CELL 30


# CELL 28: Detailed evaluation of 20% prototype-assisted model

import torch
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load best checkpoint
checkpoint_path = (
    CHECKPOINT_DIR / "fam_galnet_v2_prototype_20pct_best.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=False
)

model_20_proto.load_state_dict(
    checkpoint["model_state_dict"]
)

model_20_proto.eval()

all_predictions = []
all_targets = []

with torch.no_grad():

    for features, labels in baseline_validation_loader:

        features = features.to(DEVICE)

        logits = model_20_proto(features)

        predictions = torch.argmax(logits, dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_targets.extend(
            labels.numpy()
        )

all_predictions = np.array(all_predictions)
all_targets = np.array(all_targets)

# Calculate metrics
accuracy = accuracy_score(
    all_targets,
    all_predictions
)

macro_f1 = f1_score(
    all_targets,
    all_predictions,
    average="macro"
)

print("========== 20% PROTOTYPE-ASSISTED RESULTS ==========")

print("Best checkpoint epoch:", checkpoint["best_epoch"])

print(
    f"Best validation Macro-F1 stored: "
    f"{checkpoint['best_validation_macro_f1']:.4f}"
)

print(f"Validation Accuracy : {accuracy * 100:.2f}%")
print(f"Validation Macro-F1 : {macro_f1:.4f}")

# Classification report
print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        all_targets,
        all_predictions,
        target_names=DISPLAY_NAMES,
        zero_division=0
    )
)

report = classification_report(
    all_targets,
    all_predictions,
    target_names=DISPLAY_NAMES,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    RESULT_DIR / "prototype_assisted_20pct_validation_report.csv"
)

# Confusion matrix
cm = confusion_matrix(
    all_targets,
    all_predictions
)

print("\n========== CONFUSION MATRIX ==========")

print(
    pd.DataFrame(
        cm,
        index=[f"Actual {name}" for name in DISPLAY_NAMES],
        columns=[f"Predicted {name}" for name in DISPLAY_NAMES]
    )
)

pd.DataFrame(
    cm,
    index=DISPLAY_NAMES,
    columns=DISPLAY_NAMES
).to_csv(
    RESULT_DIR / "prototype_assisted_20pct_validation_confusion_matrix.csv"
)

print("\nEvaluation reports saved successfully!")

# ==============================================================================
# CODE CELL 31


# CELL 29: 20% Labelled + 80% Unlabelled Semi-Supervised Training

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from tqdm.auto import tqdm

# Reproducibility
torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------------- CONFIGURATION ----------------

CONFIDENCE_THRESHOLD = 0.90
EMA_DECAY = 0.99

SUPERVISED_WEIGHT = 1.0
PSEUDO_LABEL_WEIGHT = 0.50
PROTOTYPE_WEIGHT = 0.25

FEATURE_NOISE = 0.02
FEATURE_DROPOUT = 0.05

# ---------------- LOAD INITIAL MODEL ----------------

prototype_checkpoint_path = (
    CHECKPOINT_DIR / "fam_galnet_v2_prototype_20pct_best.pt"
)

prototype_checkpoint = torch.load(
    prototype_checkpoint_path,
    map_location=DEVICE,
    weights_only=False
)

student_20 = FAM_GALNet_V2().to(DEVICE)

student_20.load_state_dict(
    prototype_checkpoint["model_state_dict"]
)

teacher_20 = copy.deepcopy(student_20).to(DEVICE)

teacher_20.eval()

for parameter in teacher_20.parameters():
    parameter.requires_grad = False

# Load fixed prototypes
prototype_data = torch.load(
    CHECKPOINT_DIR / "fam_galnet_v2_20pct_initial_prototypes.pt",
    map_location="cpu",
    weights_only=False
)

prototypes_20 = F.normalize(
    prototype_data["prototypes"].to(DEVICE),
    p=2,
    dim=-1
)

# ---------------- DATA LOADERS ----------------

unlabelled_dataset_80 = TensorDataset(
    unlabelled_80_features
)

unlabelled_loader_80 = DataLoader(
    unlabelled_dataset_80,
    batch_size=64,
    shuffle=True,
    drop_last=False
)

# Reuse train_20_loader for labelled samples
supervised_criterion = nn.CrossEntropyLoss(
    weight=class_weights_20.to(DEVICE)
)

pseudo_criterion = nn.CrossEntropyLoss()

# ---------------- OPTIMIZER ----------------

optimizer = torch.optim.AdamW(
    student_20.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)

# ---------------- CHECKPOINT ----------------

best_macro_f1_semi_20 = 0.0
best_epoch_semi_20 = 0

history_semi_20 = []

semi_checkpoint_path = (
    CHECKPOINT_DIR / "fam_galnet_v2_semisupervised_20pct_best.pt"
)

print("Starting 20% semi-supervised teacher-student training...")
print("Labelled samples  :", len(labelled_20_features))
print("Unlabelled samples:", len(unlabelled_80_features))
print("Confidence threshold:", CONFIDENCE_THRESHOLD)
print("EMA decay:", EMA_DECAY)

# ---------------- TRAINING ----------------

for epoch in range(NUM_EPOCHS):

    student_20.train()
    teacher_20.eval()

    running_total_loss = 0.0
    running_supervised_loss = 0.0
    running_pseudo_loss = 0.0
    running_prototype_loss = 0.0

    total_accepted = 0
    total_unlabelled = 0

    train_predictions = []
    train_targets = []

    labelled_iterator = iter(train_20_loader)

    progress = tqdm(
        unlabelled_loader_80,
        desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}"
    )

    for (unlabelled_features,) in progress:

        # Cycle through labelled batches so every unlabelled
        # batch can be used during each epoch.
        try:
            labelled_features, labelled_targets = next(
                labelled_iterator
            )
        except StopIteration:
            labelled_iterator = iter(train_20_loader)

            labelled_features, labelled_targets = next(
                labelled_iterator
            )

        labelled_features = labelled_features.to(DEVICE)
        labelled_targets = labelled_targets.to(DEVICE)

        unlabelled_features = unlabelled_features.to(DEVICE)

        optimizer.zero_grad()

        # -------- LABELLED SUPERVISED BRANCH --------

        labelled_logits, labelled_embeddings = student_20(
            labelled_features,
            return_embedding=True
        )

        supervised_loss = supervised_criterion(
            labelled_logits,
            labelled_targets
        )

        # -------- PROTOTYPE BRANCH --------

        normalized_embeddings = F.normalize(
            labelled_embeddings,
            p=2,
            dim=1
        )

        similarities = torch.einsum(
            "bd,cpd->bcp",
            normalized_embeddings,
            prototypes_20
        )

        prototype_logits = similarities.max(dim=2).values

        prototype_logits = prototype_logits / 0.10

        prototype_loss = supervised_criterion(
            prototype_logits,
            labelled_targets
        )

        # -------- TEACHER PSEUDO-LABEL BRANCH --------

        with torch.no_grad():

            teacher_logits = teacher_20(
                unlabelled_features
            )

            teacher_probabilities = F.softmax(
                teacher_logits,
                dim=1
            )

            confidence, pseudo_labels = torch.max(
                teacher_probabilities,
                dim=1
            )

            accepted_mask = (
                confidence >= CONFIDENCE_THRESHOLD
            )

        accepted_count = accepted_mask.sum().item()

        total_accepted += accepted_count
        total_unlabelled += len(unlabelled_features)

        # -------- STUDENT UNLABELLED BRANCH --------

        # Feature-level perturbation
        perturbed_features = F.dropout(
            unlabelled_features,
            p=FEATURE_DROPOUT,
            training=True
        )

        perturbed_features = (
            perturbed_features
            + torch.randn_like(perturbed_features) * FEATURE_NOISE
        )

        student_unlabelled_logits = student_20(
            perturbed_features
        )

        if accepted_mask.any():

            pseudo_loss = pseudo_criterion(
                student_unlabelled_logits[accepted_mask],
                pseudo_labels[accepted_mask]
            )

        else:

            pseudo_loss = torch.tensor(
                0.0,
                device=DEVICE
            )

        # -------- COMBINED LOSS --------

        total_loss = (
            SUPERVISED_WEIGHT * supervised_loss
            + PSEUDO_LABEL_WEIGHT * pseudo_loss
            + PROTOTYPE_WEIGHT * prototype_loss
        )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            student_20.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        # -------- EMA TEACHER UPDATE --------

        with torch.no_grad():

            for teacher_param, student_param in zip(
                teacher_20.parameters(),
                student_20.parameters()
            ):

                teacher_param.data.mul_(EMA_DECAY).add_(
                    student_param.data,
                    alpha=1.0 - EMA_DECAY
                )

        # Statistics
        running_total_loss += total_loss.item()
        running_supervised_loss += supervised_loss.item()
        running_pseudo_loss += pseudo_loss.item()
        running_prototype_loss += prototype_loss.item()

        predictions = torch.argmax(
            labelled_logits,
            dim=1
        )

        train_predictions.extend(
            predictions.detach().cpu().numpy()
        )

        train_targets.extend(
            labelled_targets.detach().cpu().numpy()
        )

    num_steps = len(unlabelled_loader_80)

    train_accuracy = accuracy_score(
        train_targets,
        train_predictions
    )

    pseudo_label_ratio = (
        total_accepted / max(total_unlabelled, 1)
    )

    # -------- VALIDATION --------

    student_20.eval()

    validation_predictions = []
    validation_targets = []
    validation_loss_total = 0.0

    with torch.no_grad():

        for features, labels in baseline_validation_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = student_20(features)

            loss = supervised_criterion(
                logits,
                labels
            )

            validation_loss_total += loss.item()

            predictions = torch.argmax(
                logits,
                dim=1
            )

            validation_predictions.extend(
                predictions.cpu().numpy()
            )

            validation_targets.extend(
                labels.cpu().numpy()
            )

    validation_loss = (
        validation_loss_total /
        len(baseline_validation_loader)
    )

    validation_accuracy = accuracy_score(
        validation_targets,
        validation_predictions
    )

    validation_macro_f1 = f1_score(
        validation_targets,
        validation_predictions,
        average="macro"
    )

    scheduler.step(validation_macro_f1)

    current_lr = optimizer.param_groups[0]["lr"]

    print(f"\n========== EPOCH {epoch + 1}/{NUM_EPOCHS} ==========")
    print(f"Total Train Loss       : {running_total_loss / num_steps:.4f}")
    print(f"Supervised Loss        : {running_supervised_loss / num_steps:.4f}")
    print(f"Pseudo-label Loss      : {running_pseudo_loss / num_steps:.4f}")
    print(f"Prototype Loss         : {running_prototype_loss / num_steps:.4f}")
    print(f"Train Accuracy         : {train_accuracy * 100:.2f}%")
    print(f"Pseudo-label Ratio     : {pseudo_label_ratio * 100:.2f}%")
    print(f"Validation Loss        : {validation_loss:.4f}")
    print(f"Validation Accuracy    : {validation_accuracy * 100:.2f}%")
    print(f"Validation Macro-F1    : {validation_macro_f1:.4f}")
    print(f"Learning Rate          : {current_lr:.7f}")

    history_semi_20.append({
        "epoch": epoch + 1,
        "train_loss": running_total_loss / num_steps,
        "supervised_loss": running_supervised_loss / num_steps,
        "pseudo_loss": running_pseudo_loss / num_steps,
        "prototype_loss": running_prototype_loss / num_steps,
        "train_accuracy": train_accuracy,
        "pseudo_label_ratio": pseudo_label_ratio,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "validation_macro_f1": validation_macro_f1,
        "learning_rate": current_lr
    })

    # Save best student and matching EMA teacher
    if validation_macro_f1 > best_macro_f1_semi_20:

        best_macro_f1_semi_20 = validation_macro_f1
        best_epoch_semi_20 = epoch + 1

        torch.save(
            {
                "model_state_dict": student_20.state_dict(),
                "teacher_state_dict": teacher_20.state_dict(),
                "best_epoch": best_epoch_semi_20,
                "best_validation_macro_f1": best_macro_f1_semi_20,
                "confidence_threshold": CONFIDENCE_THRESHOLD,
                "ema_decay": EMA_DECAY,
                "class_weights": class_weights_20.cpu()
            },
            semi_checkpoint_path
        )

        print("Best semi-supervised checkpoint saved!")

# Save training history
pd.DataFrame(history_semi_20).to_csv(
    RESULT_DIR / "semisupervised_20pct_training_history.csv",
    index=False
)

print("\n========== 20% SEMI-SUPERVISED TRAINING COMPLETED ==========")
print("Best epoch:", best_epoch_semi_20)
print(f"Best validation Macro-F1: {best_macro_f1_semi_20:.4f}")
print("Checkpoint:", semi_checkpoint_path)

# ==============================================================================
# CODE CELL 32


# CELL 30: Detailed evaluation of 20% semi-supervised model

import torch
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load best checkpoint
checkpoint_path = (
    CHECKPOINT_DIR / "fam_galnet_v2_semisupervised_20pct_best.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=False
)

# Restore best student model
student_20.load_state_dict(
    checkpoint["model_state_dict"]
)

student_20.eval()

all_predictions = []
all_targets = []
all_probabilities = []

with torch.no_grad():

    for features, labels in baseline_validation_loader:

        features = features.to(DEVICE)

        logits = student_20(features)

        probabilities = torch.softmax(logits, dim=1)

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_targets.extend(
            labels.numpy()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

all_predictions = np.array(all_predictions)
all_targets = np.array(all_targets)
all_probabilities = np.array(all_probabilities)

# Calculate metrics
accuracy = accuracy_score(
    all_targets,
    all_predictions
)

macro_f1 = f1_score(
    all_targets,
    all_predictions,
    average="macro"
)

print("========== 20% SEMI-SUPERVISED VALIDATION RESULTS ==========")

print("Best checkpoint epoch:", checkpoint["best_epoch"])

print(
    f"Stored best Macro-F1: "
    f"{checkpoint['best_validation_macro_f1']:.4f}"
)

print(f"Validation Accuracy : {accuracy * 100:.2f}%")
print(f"Validation Macro-F1 : {macro_f1:.4f}")

# Classification report
print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        all_targets,
        all_predictions,
        target_names=DISPLAY_NAMES,
        zero_division=0
    )
)

report = classification_report(
    all_targets,
    all_predictions,
    target_names=DISPLAY_NAMES,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    RESULT_DIR / "semisupervised_20pct_validation_report.csv"
)

# Confusion matrix
cm = confusion_matrix(
    all_targets,
    all_predictions
)

print("\n========== CONFUSION MATRIX ==========")

print(
    pd.DataFrame(
        cm,
        index=[f"Actual {name}" for name in DISPLAY_NAMES],
        columns=[f"Predicted {name}" for name in DISPLAY_NAMES]
    )
)

pd.DataFrame(
    cm,
    index=DISPLAY_NAMES,
    columns=DISPLAY_NAMES
).to_csv(
    RESULT_DIR / "semisupervised_20pct_validation_confusion_matrix.csv"
)

# Save predictions and probabilities for later analysis
prediction_results = pd.DataFrame({
    "actual_class": all_targets,
    "predicted_class": all_predictions,
    "confidence": all_probabilities.max(axis=1)
})

for class_idx, class_name in enumerate(DISPLAY_NAMES):
    prediction_results[
        f"probability_{class_name}"
    ] = all_probabilities[:, class_idx]

prediction_results.to_csv(
    RESULT_DIR / "semisupervised_20pct_validation_predictions.csv",
    index=False
)

print("\nAll evaluation files saved successfully!")

# ==============================================================================
# CODE CELL 33


# CELL 31: Final validation comparison and model selection

import pandas as pd
from IPython.display import display as ipython_display

comparison = pd.DataFrame([
    {
        "Experiment": "30% Supervised",
        "Accuracy": 0.9278,
        "Macro-F1": 0.9298
    },
    {
        "Experiment": "30% Prototype-only",
        "Accuracy": 0.9366,
        "Macro-F1": 0.9336
    },
    {
        "Experiment": "30% Prototype-assisted",
        "Accuracy": 0.9385,
        "Macro-F1": 0.9354
    },
    {
        "Experiment": "30% Semi-supervised",
        "Accuracy": 0.9376,
        "Macro-F1": 0.9370
    },
    {
        "Experiment": "20% Supervised",
        "Accuracy": 0.9239,
        "Macro-F1": 0.9173
    },
    {
        "Experiment": "20% Prototype-only",
        "Accuracy": 0.9220,
        "Macro-F1": 0.9099
    },
    {
        "Experiment": "20% Prototype-assisted",
        "Accuracy": 0.9366,
        "Macro-F1": 0.9309
    },
    {
        "Experiment": "20% Semi-supervised",
        "Accuracy": 0.9405,
        "Macro-F1": 0.9391
    }
])

comparison = comparison.sort_values(
    by="Macro-F1",
    ascending=False
).reset_index(drop=True)

print("========== FINAL VALIDATION COMPARISON ==========")

print(
    comparison.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.2%}".format,
            "Macro-F1": "{:.4f}".format
        }
    )
)

# Select final model based on validation Macro-F1
FINAL_MODEL_PATH = (
    CHECKPOINT_DIR /
    "fam_galnet_v2_semisupervised_20pct_best.pt"
)

FINAL_MODEL_NAME = "20% Semi-supervised Teacher-Student"

comparison.to_csv(
    RESULT_DIR / "all_experiments_validation_comparison.csv",
    index=False
)

print("\n========== FINAL MODEL SELECTION ==========")
print("Selected model:", FINAL_MODEL_NAME)
print("Selection metric: Validation Macro-F1")
print("Selected Macro-F1: 0.9391")
print("Checkpoint:", FINAL_MODEL_PATH)

print("\nValidation comparison saved successfully!")

# ==============================================================================
# CODE CELL 34


# CELL 32: FINAL TEST SET EVALUATION

import torch
import numpy as np
import pandas as pd

from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    balanced_accuracy_score
)

# --------------------------------------------------
# 1. LOAD SELECTED MODEL
# --------------------------------------------------

FINAL_MODEL_PATH = (
    CHECKPOINT_DIR /
    "fam_galnet_v2_semisupervised_20pct_best.pt"
)

checkpoint = torch.load(
    FINAL_MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

final_model = FAM_GALNet_V2().to(DEVICE)

final_model.load_state_dict(
    checkpoint["model_state_dict"]
)

final_model.eval()

print("Final model loaded successfully!")
print("Selected checkpoint epoch:", checkpoint["best_epoch"])
print("Validation Macro-F1:", checkpoint["best_validation_macro_f1"])

# --------------------------------------------------
# 2. PREPARE TEST DATA
# --------------------------------------------------

test_dataset = TensorDataset(
    test_features,
    test_labels
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False
)

print("\nTest samples:", len(test_dataset))

# --------------------------------------------------
# 3. GENERATE TEST PREDICTIONS
# --------------------------------------------------

test_predictions = []
test_targets = []
test_probabilities = []

with torch.no_grad():

    for features, labels in test_loader:

        features = features.to(DEVICE)

        logits = final_model(features)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        test_predictions.extend(
            predictions.cpu().numpy()
        )

        test_targets.extend(
            labels.numpy()
        )

        test_probabilities.extend(
            probabilities.cpu().numpy()
        )

test_predictions = np.array(test_predictions)
test_targets = np.array(test_targets)
test_probabilities = np.array(test_probabilities)

# --------------------------------------------------
# 4. OVERALL TEST METRICS
# --------------------------------------------------

test_accuracy = accuracy_score(
    test_targets,
    test_predictions
)

test_macro_f1 = f1_score(
    test_targets,
    test_predictions,
    average="macro"
)

test_weighted_f1 = f1_score(
    test_targets,
    test_predictions,
    average="weighted"
)

test_balanced_accuracy = balanced_accuracy_score(
    test_targets,
    test_predictions
)

print("\n========== FINAL TEST RESULTS ==========")

print(f"Test Samples          : {len(test_targets)}")
print(f"Test Accuracy         : {test_accuracy * 100:.2f}%")
print(f"Test Macro-F1         : {test_macro_f1:.4f}")
print(f"Test Weighted-F1      : {test_weighted_f1:.4f}")
print(f"Test Balanced Accuracy: {test_balanced_accuracy * 100:.2f}%")

# --------------------------------------------------
# 5. CLASSIFICATION REPORT
# --------------------------------------------------

print("\n========== TEST CLASSIFICATION REPORT ==========")

print(
    classification_report(
        test_targets,
        test_predictions,
        target_names=DISPLAY_NAMES,
        zero_division=0
    )
)

report = classification_report(
    test_targets,
    test_predictions,
    target_names=DISPLAY_NAMES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    RESULT_DIR / "final_test_classification_report.csv"
)

# --------------------------------------------------
# 6. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    test_targets,
    test_predictions,
    labels=np.arange(NUM_CLASSES)
)

print("\n========== TEST CONFUSION MATRIX ==========")

print(
    pd.DataFrame(
        cm,
        index=[f"Actual {name}" for name in DISPLAY_NAMES],
        columns=[f"Predicted {name}" for name in DISPLAY_NAMES]
    )
)

pd.DataFrame(
    cm,
    index=DISPLAY_NAMES,
    columns=DISPLAY_NAMES
).to_csv(
    RESULT_DIR / "final_test_confusion_matrix.csv"
)

# --------------------------------------------------
# 7. ROC-AUC
# --------------------------------------------------

print("\n========== MULTICLASS ROC-AUC ==========")

try:

    macro_auc = roc_auc_score(
        test_targets,
        test_probabilities,
        multi_class="ovr",
        average="macro"
    )

    weighted_auc = roc_auc_score(
        test_targets,
        test_probabilities,
        multi_class="ovr",
        average="weighted"
    )

    print(f"Macro ROC-AUC    : {macro_auc:.4f}")
    print(f"Weighted ROC-AUC : {weighted_auc:.4f}")

    class_auc = {}

    for class_idx, class_name in enumerate(DISPLAY_NAMES):

        binary_targets = (
            test_targets == class_idx
        ).astype(int)

        auc = roc_auc_score(
            binary_targets,
            test_probabilities[:, class_idx]
        )

        class_auc[class_name] = auc

        print(f"{class_name} ROC-AUC: {auc:.4f}")

except ValueError as error:

    macro_auc = np.nan
    weighted_auc = np.nan
    class_auc = {}

    print("ROC-AUC could not be calculated:", error)

# --------------------------------------------------
# 8. CLASS-WISE SENSITIVITY AND SPECIFICITY
# --------------------------------------------------

print("\n========== SENSITIVITY AND SPECIFICITY ==========")

sensitivity_specificity = []

for class_idx, class_name in enumerate(DISPLAY_NAMES):

    tp = cm[class_idx, class_idx]

    fn = cm[class_idx, :].sum() - tp

    fp = cm[:, class_idx].sum() - tp

    tn = cm.sum() - tp - fn - fp

    sensitivity = tp / (tp + fn) if (tp + fn) else 0

    specificity = tn / (tn + fp) if (tn + fp) else 0

    sensitivity_specificity.append({
        "Class": class_name,
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "ROC_AUC": class_auc.get(class_name, np.nan)
    })

    print(
        f"{class_name:15s} | "
        f"Sensitivity: {sensitivity:.4f} | "
        f"Specificity: {specificity:.4f}"
    )

ss_df = pd.DataFrame(sensitivity_specificity)

ss_df.to_csv(
    RESULT_DIR / "final_test_sensitivity_specificity.csv",
    index=False
)

# --------------------------------------------------
# 9. SAVE FINAL TEST SUMMARY
# --------------------------------------------------

test_summary = pd.DataFrame([{
    "Model": "FAM_GALNet_V2_20pct_SemiSupervised",
    "Best_Epoch": checkpoint["best_epoch"],
    "Validation_Macro_F1": checkpoint["best_validation_macro_f1"],
    "Test_Accuracy": test_accuracy,
    "Test_Macro_F1": test_macro_f1,
    "Test_Weighted_F1": test_weighted_f1,
    "Test_Balanced_Accuracy": test_balanced_accuracy,
    "Test_Macro_ROC_AUC": macro_auc,
    "Test_Weighted_ROC_AUC": weighted_auc
}])

test_summary.to_csv(
    RESULT_DIR / "final_test_summary.csv",
    index=False
)

# Save predictions and probabilities
prediction_df = pd.DataFrame({
    "actual_class": test_targets,
    "predicted_class": test_predictions,
    "confidence": test_probabilities.max(axis=1)
})

for class_idx, class_name in enumerate(DISPLAY_NAMES):

    prediction_df[
        f"probability_{class_name}"
    ] = test_probabilities[:, class_idx]

prediction_df.to_csv(
    RESULT_DIR / "final_test_predictions.csv",
    index=False
)

print("\n========== FINAL TEST EVALUATION COMPLETED ==========")
print("All test evaluation results saved successfully!")
print("Results directory:", RESULT_DIR)

# ==============================================================================
# CODE CELL 35


# CELL 33: FINAL MODEL EVALUATION VISUALIZATIONS

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

# --------------------------------------------------
# 1. CONFUSION MATRIX - RAW COUNTS
# --------------------------------------------------

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=DISPLAY_NAMES,
    yticklabels=DISPLAY_NAMES,
    linewidths=0.5,
    cbar=True
)

plt.title(
    "FAM_GALNet_V2 - Test Confusion Matrix",
    fontsize=15,
    pad=15
)

plt.xlabel("Predicted Class", fontsize=12)
plt.ylabel("Actual Class", fontsize=12)

plt.xticks(rotation=20, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "final_test_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# --------------------------------------------------
# 2. NORMALIZED CONFUSION MATRIX
# --------------------------------------------------

cm_normalized = (
    cm.astype("float") /
    cm.sum(axis=1, keepdims=True)
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm_normalized,
    annot=True,
    fmt=".2%",
    cmap="YlGnBu",
    xticklabels=DISPLAY_NAMES,
    yticklabels=DISPLAY_NAMES,
    linewidths=0.5,
    vmin=0,
    vmax=1
)

plt.title(
    "FAM_GALNet_V2 - Normalized Test Confusion Matrix",
    fontsize=15,
    pad=15
)

plt.xlabel("Predicted Class", fontsize=12)
plt.ylabel("Actual Class", fontsize=12)

plt.xticks(rotation=20, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "final_test_normalized_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# --------------------------------------------------
# 3. MULTICLASS ROC CURVES
# --------------------------------------------------

binary_targets = label_binarize(
    test_targets,
    classes=np.arange(NUM_CLASSES)
)

plt.figure(figsize=(9, 7))

for class_idx, class_name in enumerate(DISPLAY_NAMES):

    fpr, tpr, thresholds = roc_curve(
        binary_targets[:, class_idx],
        test_probabilities[:, class_idx]
    )

    class_auc_value = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{class_name} (AUC = {class_auc_value:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    label="Random Classifier"
)

plt.title(
    "FAM_GALNet_V2 - Multiclass ROC Curves",
    fontsize=15,
    pad=15
)

plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)

plt.legend(loc="lower right")
plt.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "final_test_multiclass_roc_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# --------------------------------------------------
# 4. PER-CLASS METRICS COMPARISON
# --------------------------------------------------

class_metrics = report_df.loc[
    DISPLAY_NAMES,
    ["precision", "recall", "f1-score"]
].copy()

class_metrics.index.name = "Class"

print("\n========== PER-CLASS TEST METRICS ==========")
print(class_metrics.round(4))

ax = class_metrics.plot(
    kind="bar",
    figsize=(10, 6),
    width=0.75
)

plt.title(
    "FAM_GALNet_V2 - Per-Class Test Performance",
    fontsize=15,
    pad=15
)

plt.xlabel("Class", fontsize=12)
plt.ylabel("Score", fontsize=12)

plt.ylim(0, 1.05)
plt.xticks(rotation=15, ha="right")

plt.legend(
    title="Metric",
    loc="lower right"
)

plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "final_test_per_class_metrics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# --------------------------------------------------
# 5. SAVE PER-CLASS METRICS
# --------------------------------------------------

class_metrics.to_csv(
    RESULT_DIR / "final_test_per_class_metrics.csv"
)

print("\n========== VISUALIZATION COMPLETED ==========")
print("All four figures saved in:")
print(RESULT_DIR)

print("\nSaved figures:")
print("1. final_test_confusion_matrix.png")
print("2. final_test_normalized_confusion_matrix.png")
print("3. final_test_multiclass_roc_curves.png")
print("4. final_test_per_class_metrics.png")

# ==============================================================================
# CODE CELL 36


# CELL 34: COMPARISON WITH THE RESEARCH PAPER

import pandas as pd

# --------------------------------------------------
# 1. REPORTED PAPER RESULTS - TABLE 18
# --------------------------------------------------

paper_results = {
    "Accuracy": 0.93,
    "Precision": 0.93,
    "Recall": 0.93,
    "F1-score": 0.92
}

# --------------------------------------------------
# 2. OUR FINAL MODEL TEST RESULTS
# --------------------------------------------------

our_results = {
    "Accuracy": test_accuracy,
    "Precision": report_df.loc["macro avg", "precision"],
    "Recall": report_df.loc["macro avg", "recall"],
    "F1-score": test_macro_f1
}

# --------------------------------------------------
# 3. BUILD COMPARISON TABLE
# --------------------------------------------------

comparison_data = []

for metric in paper_results:

    paper_value = paper_results[metric]
    our_value = our_results[metric]

    comparison_data.append({
        "Metric": metric,
        "Research Paper - FreeMatch (20%)": paper_value,
        "Our FAM_GALNet_V2 (20%)": our_value,
        "Difference (percentage points)": (
            our_value - paper_value
        ) * 100
    })

paper_comparison = pd.DataFrame(comparison_data)

print("========== RESEARCH PAPER COMPARISON ==========")

print(
    paper_comparison.to_string(
        index=False,
        formatters={
            "Research Paper - FreeMatch (20%)": "{:.4f}".format,
            "Our FAM_GALNet_V2 (20%)": "{:.4f}".format,
            "Difference (percentage points)": "{:+.2f}".format
        }
    )
)

# --------------------------------------------------
# 4. SAVE COMPARISON
# --------------------------------------------------

paper_comparison.to_csv(
    RESULT_DIR / "research_paper_comparison_20pct.csv",
    index=False
)

# --------------------------------------------------
# 5. DISPLAY NUMERICAL ACCURACY IMPROVEMENT
# --------------------------------------------------

accuracy_improvement = (
    test_accuracy - paper_results["Accuracy"]
) * 100

f1_improvement = (
    test_macro_f1 - paper_results["F1-score"]
)

print("\n========== COMPARISON SUMMARY ==========")

print(
    f"Our test accuracy: {test_accuracy * 100:.2f}%"
)

print(
    f"Paper reported accuracy: "
    f"{paper_results['Accuracy'] * 100:.2f}%"
)

print(
    f"Numerical accuracy difference: "
    f"{accuracy_improvement:+.2f} percentage points"
)

print(
    f"Our test Macro-F1: {test_macro_f1:.4f}"
)

print(
    f"Paper reported F1-score: "
    f"{paper_results['F1-score']:.4f}"
)

print(
    f"Numerical F1 difference: {f1_improvement:+.4f}"
)

print("\nComparison saved successfully!")
print(RESULT_DIR / "research_paper_comparison_20pct.csv")

print("\nIMPORTANT:")
print(
    "The paper's F1 aggregation and exact evaluation protocol "
    "must be verified before claiming a definitive improvement."
)

# ==============================================================================
# CODE CELL 37


# CELL 35: BOOTSTRAP CONFIDENCE INTERVALS

import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

N_BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 42

rng = np.random.default_rng(BOOTSTRAP_SEED)

accuracy_scores = []
macro_f1_scores = []

# Indices belonging to each actual class
class_indices = {
    class_idx: np.where(test_targets == class_idx)[0]
    for class_idx in range(NUM_CLASSES)
}

# --------------------------------------------------
# 2. STRATIFIED BOOTSTRAP
# --------------------------------------------------

for iteration in range(N_BOOTSTRAPS):

    sampled_indices = []

    for class_idx in range(NUM_CLASSES):

        indices = class_indices[class_idx]

        sampled = rng.choice(
            indices,
            size=len(indices),
            replace=True
        )

        sampled_indices.extend(sampled)

    sampled_indices = np.array(sampled_indices)

    y_true_sample = test_targets[sampled_indices]
    y_pred_sample = test_predictions[sampled_indices]

    accuracy_scores.append(
        accuracy_score(
            y_true_sample,
            y_pred_sample
        )
    )

    macro_f1_scores.append(
        f1_score(
            y_true_sample,
            y_pred_sample,
            average="macro",
            zero_division=0
        )
    )

accuracy_scores = np.array(accuracy_scores)
macro_f1_scores = np.array(macro_f1_scores)

# --------------------------------------------------
# 3. CALCULATE 95% CONFIDENCE INTERVALS
# --------------------------------------------------

accuracy_ci = np.percentile(
    accuracy_scores,
    [2.5, 97.5]
)

macro_f1_ci = np.percentile(
    macro_f1_scores,
    [2.5, 97.5]
)

# --------------------------------------------------
# 4. DISPLAY RESULTS
# --------------------------------------------------

print("========== BOOTSTRAP CONFIDENCE INTERVALS ==========")

print(f"Bootstrap repetitions: {N_BOOTSTRAPS}")

print(
    f"\nTest Accuracy: {test_accuracy * 100:.2f}%"
)

print(
    f"95% CI: "
    f"[{accuracy_ci[0] * 100:.2f}%, "
    f"{accuracy_ci[1] * 100:.2f}%]"
)

print(
    f"\nTest Macro-F1: {test_macro_f1:.4f}"
)

print(
    f"95% CI: "
    f"[{macro_f1_ci[0]:.4f}, "
    f"{macro_f1_ci[1]:.4f}]"
)

# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

bootstrap_results = pd.DataFrame([
    {
        "Metric": "Accuracy",
        "Observed": test_accuracy,
        "CI_Lower_95": accuracy_ci[0],
        "CI_Upper_95": accuracy_ci[1]
    },
    {
        "Metric": "Macro-F1",
        "Observed": test_macro_f1,
        "CI_Lower_95": macro_f1_ci[0],
        "CI_Upper_95": macro_f1_ci[1]
    }
])

bootstrap_results.to_csv(
    RESULT_DIR / "final_test_bootstrap_confidence_intervals.csv",
    index=False
)

print("\nBootstrap results saved successfully!")
print(
    RESULT_DIR /
    "final_test_bootstrap_confidence_intervals.csv"
)

print(
    "\nNote: These intervals quantify sample-level uncertainty "
    "on this test set. They do not measure variation across "
    "independent training runs or patient cohorts."
)

# ==============================================================================
# CODE CELL 38


# CELL 35: FINAL RESEARCH RESULTS CONSOLIDATION

import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. FINAL EXPERIMENT INFORMATION
# --------------------------------------------------

FINAL_MODEL_NAME = "FAM_GALNet_V2"
FINAL_METHOD = "20% Semi-supervised Teacher-Student"
FINAL_BACKBONE = "DINOv3 ViT-Small Patch16"
FINAL_EPOCH = int(checkpoint["best_epoch"])

# --------------------------------------------------
# 2. FINAL TEST METRICS
# --------------------------------------------------

final_results = {
    "Model": FINAL_MODEL_NAME,
    "Training_Method": FINAL_METHOD,
    "Feature_Extractor": FINAL_BACKBONE,
    "Labelled_Training_Samples": 1007,
    "Unlabelled_Training_Samples": 4030,
    "Validation_Samples": 1025,
    "Test_Samples": len(test_targets),
    "Best_Epoch": FINAL_EPOCH,
    "Validation_Macro_F1": float(
        checkpoint["best_validation_macro_f1"]
    ),
    "Test_Accuracy": float(test_accuracy),
    "Test_Macro_F1": float(test_macro_f1),
    "Test_Weighted_F1": float(test_weighted_f1),
    "Test_Balanced_Accuracy": float(test_balanced_accuracy),
    "Test_Macro_ROC_AUC": float(macro_auc),
    "Test_Weighted_ROC_AUC": float(weighted_auc),
    "Bootstrap_Accuracy_CI_Lower": 0.9301,
    "Bootstrap_Accuracy_CI_Upper": 0.9563,
    "Bootstrap_Macro_F1_CI_Lower": 0.9177,
    "Bootstrap_Macro_F1_CI_Upper": 0.9547,
    "Bootstrap_Repetitions": 2000
}

final_results_df = pd.DataFrame([final_results])

final_results_df.to_csv(
    RESULT_DIR / "final_research_results.csv",
    index=False
)

# --------------------------------------------------
# 3. PER-CLASS FINAL RESULTS
# --------------------------------------------------

final_class_results = report_df.loc[
    DISPLAY_NAMES,
    ["precision", "recall", "f1-score", "support"]
].copy()

final_class_results.index.name = "Class"

final_class_results.to_csv(
    RESULT_DIR / "final_research_classwise_results.csv"
)

# --------------------------------------------------
# 4. RESEARCH PAPER COMPARISON
# --------------------------------------------------

paper_summary = """
Research paper comparison (20% labelled setting):

FreeMatch reported:
Accuracy  : 93%
Precision : 93%
Recall    : 93%
F1-score  : 92%

Our FAM_GALNet_V2 reported:
Accuracy  : 94.37%
Macro precision : {:.2f}%
Macro recall    : {:.2f}%
Macro F1-score  : {:.4f}

Numerical differences:
Accuracy : +1.37 percentage points
F1-score : +0.0170

Important: The paper's metric aggregation and evaluation protocol
must be verified before claiming a definitive improvement.
""".format(
    report_df.loc["macro avg", "precision"] * 100,
    report_df.loc["macro avg", "recall"] * 100,
    test_macro_f1
)

# --------------------------------------------------
# 5. METHODOLOGY AND LIMITATIONS
# --------------------------------------------------

methodology = """
FINAL RESEARCH EXPERIMENT SUMMARY
=================================

Task:
Four-class chest X-ray image classification.

Classes:
1. COVID-19
2. Normal
3. Pneumonia
4. Tuberculosis

Dataset:
7,135 original images before duplicate removal and split creation.

Final split:
Training   : 5,037 images
Validation : 1,025 images
Testing    : 1,030 images

Label availability:
20% labelled training data  : 1,007 images
80% unlabelled training data: 4,030 images

Feature extraction:
Frozen pretrained DINOv3 ViT-Small Patch16 backbone.
Feature dimension: 384.

Classification architecture:
FAM_GALNet_V2.
Feature projection: 384 -> 256 -> 128.
Classification head: 128 -> 4.

Semi-supervised learning:
Teacher-student learning with exponential moving average.
Confidence-based pseudo-label selection.
Prototype-assisted learning.
Feature-level perturbations.

Model selection:
Selected using validation Macro-F1.
Best checkpoint: Epoch 17.

Final test results:
Accuracy: {:.4f}
Macro-F1: {:.4f}
Weighted-F1: {:.4f}
Balanced accuracy: {:.4f}
Macro ROC-AUC: {:.4f}

Bootstrap confidence intervals:
Accuracy: 93.01% - 95.63%
Macro-F1: 0.9177 - 0.9547
Bootstrap repetitions: 2,000.

METHODOLOGICAL LIMITATIONS
==========================

1. Patient-level grouping was verified for Pneumonia images.
   The other classes did not provide reliable patient identifiers;
   they were split at image level.

2. Exact duplicate images were removed across the final splits.
   However, image-level separation does not guarantee that images
   from the same patient are independent for every class.

3. The backbone was frozen. The extracted features were used to
   train the classification and semi-supervised components.

4. Pseudo-label acceptance rate measures accepted predictions,
   not the actual correctness of pseudo-labels.

5. The reported bootstrap intervals quantify sample-level
   uncertainty on this test set. They do not measure variation
   across independent training runs or external patient cohorts.

6. The paper comparison is numerical. A definitive superiority
   claim requires comparable splits, test protocols, and metric
   definitions.

7. This is an experimental research model, not a clinically
   validated diagnostic system.
""".format(
    test_accuracy,
    test_macro_f1,
    test_weighted_f1,
    test_balanced_accuracy,
    macro_auc
)

# --------------------------------------------------
# 6. SAVE COMPLETE TEXT SUMMARY
# --------------------------------------------------

summary_path = RESULT_DIR / "final_research_summary.txt"

with open(summary_path, "w", encoding="utf-8") as file:

    file.write(methodology)

    file.write("\n\n")
    file.write("=" * 60)
    file.write("\nRESEARCH PAPER COMPARISON\n")
    file.write("=" * 60)
    file.write("\n")
    file.write(paper_summary)

# --------------------------------------------------
# 7. FINAL OUTPUT
# --------------------------------------------------

print("========== FINAL RESEARCH RESULTS ==========")

print(final_results_df.T.to_string(header=False))

print("\n========== PER-CLASS RESULTS ==========")
print(final_class_results.round(4))

print("\n========== FILES SAVED ==========")

print(RESULT_DIR / "final_research_results.csv")
print(RESULT_DIR / "final_research_classwise_results.csv")
print(summary_path)

print("\nResearch results consolidation completed!")

# ==============================================================================
# MARKDOWN CELL 39

#
# from pathlib import Path
#
# document = """
# FAM_GALNet_V2 - RESEARCH SUMMARY
# ================================
#
# OBJECTIVE
# Four-class chest X-ray classification:
# COVID-19, Normal, Pneumonia and Tuberculosis.
#
# REFERENCE METHODOLOGY
# The research paper uses MobileNet-family CNN
# architectures and semi-supervised methods such as
# FixMatch, FlexMatch and FreeMatch.
#
# PROPOSED METHODOLOGY
# FAM_GALNet_V2 combines:
# - Pretrained DINOv3 feature extraction.
# - A lightweight neural classification network.
# - K-Means class prototypes.
# - EMA teacher-student learning.
# - Confidence-based pseudo-labeling.
# - Feature-level consistency learning.
#
# EXPERIMENTAL SETUP
# Training images: 5,037
# Validation images: 1,025
# Test images: 1,030
# Labelled training images: 1,007 (20%)
# Unlabelled training images: 4,030 (80%)
#
# FINAL TEST RESULTS
# Accuracy: 94.37%
# Macro Precision: 93.71%
# Macro Recall: 93.89%
# Macro-F1: 0.9370
# Weighted-F1: 0.9444
# Macro ROC-AUC: 0.9916
#
# COMPARISON WITH FREEMATCH (20%)
#
# Metric       Paper       Proposed
# Accuracy     93.00%      94.37%
# Precision    93.00%      93.71%
# Recall       93.00%      93.89%
# F1-score     92.00%      93.70%
#
# CONCLUSION
# FAM_GALNet_V2 achieved higher numerical results
# than the paper's reported 20% FreeMatch results.
#
# However, differences in dataset splits and
# evaluation protocols must be considered before
# claiming definitive superiority.
#
# LIMITATIONS
# Patient-level separation was verified only for
# Pneumonia. External validation and multiple
# training runs are recommended.
#
# This model is an experimental research system,
# not a clinically validated diagnostic tool.
# """
#
# path = (
#     Path("/content/gdrive/MyDrive/FAM_GALNet_Research_Final_V2")
#     / "RESEARCH_SUMMARY.txt"
# )
#
# path.write_text(document.strip(), encoding="utf-8")
#
# print("Research summary saved successfully:")
# print(path)

# ==============================================================================
# CODE CELL 40


# CELL 37: Upload and classify a chest X-ray

from google.colab import files
from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

CLASS_NAMES = [
    "COVID-19",
    "Normal",
    "Pneumonia",
    "Tuberculosis"
]

# Load the best trained classifier checkpoint
checkpoint_path = (
    "/content/gdrive/MyDrive/FAM_GALNet_Research_Final_V2/"
    "checkpoints/fam_galnet_v2_semisupervised_20pct_best.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])

# Evaluation mode
model.eval()
backbone.eval()

# Upload image
print("Upload a chest X-ray image:")
uploaded = files.upload()

if uploaded:

    image_name = next(iter(uploaded))
    image = Image.open(image_name).convert("RGB")

    # Apply training preprocessing
    image_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    # Extract features and predict
    with torch.inference_mode():

        image_features = backbone(image_tensor)
        logits = model(image_features)
        probabilities = F.softmax(logits, dim=1)

    predicted_index = probabilities.argmax(dim=1).item()
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = probabilities[0, predicted_index].item() * 100

    # Display image
    plt.figure(figsize=(5, 5))
    plt.imshow(image, cmap="gray")
    plt.title("Uploaded Chest X-ray")
    plt.axis("off")
    plt.show()

    # Display results
    print("\n========== PREDICTION RESULTS ==========")
    print(f"Predicted Class : {predicted_class}")
    print(f"Confidence      : {confidence:.2f}%")

    print("\n========== CLASS PROBABILITIES ==========")

    for i, class_name in enumerate(CLASS_NAMES):
        score = probabilities[0, i].item() * 100
        print(f"{class_name:15s}: {score:.2f}%")

# ==============================================================================
# MARKDOWN CELL 41

# Your proposed framework consists of the following components:
# Component	What you used
# Feature extractor	Pretrained DINOv3 ViT-Small Patch16
# Feature dimension	384
# Classifier	FAM_GALNet_V2
# Classifier architecture	MLP, LayerNorm, GELU, Dropout
# Prototype learning	K-Means, 3 prototypes per class
# Semi-supervised learning	EMA teacher–student framework
# Pseudo-labelling	Confidence threshold of 0.90
# Training strategy	20% labelled + 80% unlabelled data
# Classification	Four classes
#
# Four classification categories:
# - COVID-19
# - Normal
# - Pneumonia
# - Tuberculosis
#

# ==============================================================================
# CODE CELL 42


from google.colab import drive

drive.mount('/content/gdrive')
