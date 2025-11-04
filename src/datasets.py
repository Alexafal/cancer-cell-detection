"""
Dataset classes for cancer cell detection.

This module contains custom PyTorch Dataset classes for loading and processing
cancer cell images and annotations.
"""

import os
import random
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class CellRandomDataset(Dataset):
    """
    Dataset that samples random crops from full images.
    Useful for data augmentation and increasing dataset diversity.
    """
    
    def __init__(self, num_crops, image_folder, csv_folder, crop_size=[224, 224], transforms=None):
        """
        Args:
            num_crops: Number of random crops per image
            image_folder: Path to folder containing images
            csv_folder: Path to folder containing CSV annotations
            crop_size: [width, height] of crops
            transforms: Optional transforms to apply
        """
        self.tiles = []
        self.transforms = transforms

        for fname in sorted(os.listdir(image_folder)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            base = os.path.splitext(fname)[0]
            img_path = os.path.join(image_folder, fname)
            csv_path = os.path.join(csv_folder, base + ".png.csv")
            
            if not os.path.exists(csv_path):
                continue

            image = Image.open(img_path)
            csv_data = pd.read_csv(csv_path)

            img_width, img_height = image.size
            tile_w, tile_h = crop_size

            for _ in range(num_crops):
                left = random.randint(0, img_width - tile_w)
                upper = random.randint(0, img_height - tile_h)
                right = left + tile_w
                lower = upper + tile_h

                tile_img = image.crop((left, upper, right, lower))

                in_tile = csv_data[
                    (csv_data["Centroid X pixel"] >= left) &
                    (csv_data["Centroid X pixel"] < right) &
                    (csv_data["Centroid Y pixel"] >= upper) &
                    (csv_data["Centroid Y pixel"] < lower)
                ].copy()

                in_tile["Centroid X pixel"] -= left
                in_tile["Centroid Y pixel"] -= upper

                boxes = []
                labels = []

                for _, row_data in in_tile.iterrows():
                    x, y = row_data["Centroid X pixel"], row_data["Centroid Y pixel"]
                    w, h = row_data["max caliper pixel"], row_data["min caliper pixel"]
                    label_str = row_data["class"]

                    if pd.isna(w) or pd.isna(h) or w <= 1 or h <= 1 or w > 200 or h > 200:
                        continue

                    x_min = max(x - h / 2, 0)
                    y_min = max(y - h / 2, 0)
                    x_max = min(x + h / 2, tile_w)
                    y_max = min(y + h / 2, tile_h)

                    if x_max <= x_min or y_max <= y_min:
                        continue

                    boxes.append([x_min, y_min, x_max, y_max])
                    labels.append(self._parse_bcl6_status(label_str))

                if boxes:
                    boxes = torch.tensor(boxes, dtype=torch.float32)
                    labels = torch.tensor(labels, dtype=torch.int64)
                else:
                    continue

                target = {
                    'boxes': boxes,
                    'labels': labels
                }

                self.tiles.append((tile_img, target))

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        img, target = self.tiles[idx]
        if self.transforms:
            img = self.transforms(img)
        return img, target
    
    @staticmethod
    def _parse_bcl6_status(label_str):
        """Parse BCL6 status from label string."""
        if 'BCL6 +' in label_str:
            return 1  # BCL6+
        elif 'BCL6 -' in label_str:
            return 2  # BCL6−
        else:
            return 0  # unknown


class CellFolderDataset(Dataset):
    """
    Dataset that divides images into fixed grid tiles.
    Creates a systematic 8x8 grid of tiles per image.
    """
    
    def __init__(self, image_folder, csv_folder, cuts, resize=256, transforms=None):
        """
        Args:
            image_folder: Path to folder containing images
            csv_folder: Path to folder containing CSV annotations
            cuts: Number of divisions per side (e.g., 8 for 8x8 grid)
            resize: Resize tiles to this size
            transforms: Optional transforms to apply
        """
        self.tiles = []
        self.transforms = transforms

        for fname in sorted(os.listdir(image_folder)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            base = os.path.splitext(fname)[0]
            img_path = os.path.join(image_folder, fname)
            csv_path = os.path.join(csv_folder, base + ".png.csv")
            
            if not os.path.exists(csv_path):
                continue

            image = Image.open(img_path)
            csv_data = pd.read_csv(csv_path)

            img_width, img_height = image.size
            tile_width = img_width // cuts
            tile_height = img_height // cuts

            for row in range(cuts):
                for col in range(cuts):
                    left = col * tile_width
                    upper = row * tile_height
                    right = left + tile_width
                    lower = upper + tile_height

                    tile_img = image.crop((left, upper, right, lower))

                    in_tile = csv_data[
                        (csv_data["Centroid X pixel"] >= left) &
                        (csv_data["Centroid X pixel"] < right) &
                        (csv_data["Centroid Y pixel"] >= upper) &
                        (csv_data["Centroid Y pixel"] < lower)
                    ].copy()

                    in_tile["Centroid X pixel"] -= left
                    in_tile["Centroid Y pixel"] -= upper

                    boxes = []
                    labels = []

                    W, H = tile_img.size

                    for _, row_data in in_tile.iterrows():
                        x, y = row_data["Centroid X pixel"], row_data["Centroid Y pixel"]
                        w, h = row_data["max caliper pixel"], row_data["min caliper pixel"]
                        label_str = row_data["class"]
                        
                        if pd.isna(w) or pd.isna(h) or w <= 1 or h <= 1 or w > 200 or h > 200:
                            continue
                        
                        scale_x = resize / W
                        scale_y = resize / H

                        x_min = max(x - h / 2, 0) * scale_x
                        y_min = max(y - h / 2, 0) * scale_y
                        x_max = min(x + h / 2, W) * scale_x
                        y_max = min(y + h / 2, H) * scale_y

                        if x_max <= x_min or y_max <= y_min:
                            continue

                        boxes.append([x_min, y_min, x_max, y_max])
                        labels.append(self._parse_bcl6_status(label_str))

                    if boxes:
                        boxes = torch.tensor(boxes, dtype=torch.float32)
                        labels = torch.tensor(labels, dtype=torch.int64)
                    else:
                        continue

                    target = {
                        'boxes': boxes,
                        'labels': labels
                    }

                    self.tiles.append((tile_img, target))

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        img, target = self.tiles[idx]
        if self.transforms:
            img = self.transforms(img)
        return img, target
    
    @staticmethod
    def _parse_bcl6_status(label_str):
        """Parse BCL6 status from label string."""
        if 'BCL6 +' in label_str:
            return 1  # BCL6+
        elif 'BCL6 -' in label_str:
            return 2  # BCL6−
        else:
            return 0  # unknown


class CellFolderDatasetWithBlank(Dataset):
    """
    Dataset that includes tiles with no cells (blank tiles).
    Useful for training with negative examples.
    """
    
    def __init__(self, image_folder, csv_folder, cuts, resize=256, transforms=None):
        """
        Args:
            image_folder: Path to folder containing images
            csv_folder: Path to folder containing CSV annotations
            cuts: Number of divisions per side
            resize: Resize tiles to this size
            transforms: Optional transforms to apply
        """
        self.tiles = []
        self.transforms = transforms

        for fname in sorted(os.listdir(image_folder)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            base = os.path.splitext(fname)[0]
            img_path = os.path.join(image_folder, fname)
            csv_path = os.path.join(csv_folder, base + ".png.csv")
            
            if not os.path.exists(csv_path):
                continue

            image = Image.open(img_path)
            csv_data = pd.read_csv(csv_path)

            img_width, img_height = image.size
            tile_width = img_width // cuts
            tile_height = img_height // cuts

            for row in range(cuts):
                for col in range(cuts):
                    left = col * tile_width
                    upper = row * tile_height
                    right = left + tile_width
                    lower = upper + tile_height

                    tile_img = image.crop((left, upper, right, lower))

                    in_tile = csv_data[
                        (csv_data["Centroid X pixel"] >= left) &
                        (csv_data["Centroid X pixel"] < right) &
                        (csv_data["Centroid Y pixel"] >= upper) &
                        (csv_data["Centroid Y pixel"] < lower)
                    ].copy()

                    in_tile["Centroid X pixel"] -= left
                    in_tile["Centroid Y pixel"] -= upper

                    boxes = []
                    labels = []

                    W, H = tile_img.size

                    for _, row_data in in_tile.iterrows():
                        x, y = row_data["Centroid X pixel"], row_data["Centroid Y pixel"]
                        w, h = row_data["max caliper pixel"], row_data["min caliper pixel"]
                        label_str = row_data["class"]
                        
                        if pd.isna(w) or pd.isna(h) or w <= 1 or h <= 1 or w > 200 or h > 200:
                            continue
                        
                        scale_x = resize / W
                        scale_y = resize / H

                        x_min = max(x - h / 2, 0) * scale_x
                        y_min = max(y - h / 2, 0) * scale_y
                        x_max = min(x + h / 2, W) * scale_x
                        y_max = min(y + h / 2, H) * scale_y

                        if x_max <= x_min or y_max <= y_min:
                            continue

                        boxes.append([x_min, y_min, x_max, y_max])
                        labels.append(self._parse_bcl6_status(label_str))

                    if boxes:
                        boxes = torch.tensor(boxes, dtype=torch.float32)
                        labels = torch.tensor(labels, dtype=torch.int64)
                    else:
                        boxes = torch.zeros((0, 4), dtype=torch.float32)
                        labels = torch.zeros((0,), dtype=torch.int64)

                    target = {
                        'boxes': boxes,
                        'labels': labels
                    }

                    self.tiles.append((tile_img, target))

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        img, target = self.tiles[idx]
        if self.transforms:
            img = self.transforms(img)
        return img, target
    
    @staticmethod
    def _parse_bcl6_status(label_str):
        """Parse BCL6 status from label string."""
        if 'BCL6 +' in label_str:
            return 1  # BCL6+
        elif 'BCL6 -' in label_str:
            return 2  # BCL6−
        else:
            return 0  # unknown


def collate_fn(batch):
    """Custom collate function for DataLoader."""
    return tuple(zip(*batch))


