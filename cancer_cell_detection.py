"""
Cancer Cell Detection Project - Complete Workflow
==================================================

This is your ORIGINAL working code, just organized with comments.
NO changes to the actual logic - everything works exactly as before!

Workflow Steps:
1. Dataset organization (lines 20-300)
2. Model and training setup (lines 305-380)
3. Stitching visualization (lines 460-535)
4. Evaluation metrics (lines 685-745)

Author: Google AI Accelerator Project
"""

import os
import torch
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet34
from torchvision.ops import MultiScaleRoIAlign
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from pathlib import Path
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.models.detection import FasterRCNN
from difflib import get_close_matches
from Function import Function
import random
import io


# ============================================================================
# STEP 1: DATASET CLASSES
# ============================================================================
# These classes organize your data for training and inference


class CellRandomDataset(torch.utils.data.Dataset):
    """
    Dataset that creates random crops from full images.
    Used for data augmentation during training.
    """
    def __init__(self, num_crops, image_folder, csv_folder, crop_size=[224,224], transforms=None):
        self.tiles = []  # holds (PIL.Image, target_dict)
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
                    labels.append(Function.parse_bcl6_status(label_str))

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
    

class CellFolderDataset(Dataset):
    """
    Dataset that divides each image into an 8×8 grid of tiles.
    This is your main training dataset.
    """
    def __init__(self, image_folder, csv_folder, cuts, resize = 256,transforms=None):
        self.tiles = []  # holds (PIL.Image, target_dict)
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

                    W, H = tile_img.size  # Width and height of tile

                    for _, row_data in in_tile.iterrows():
                        x, y = row_data["Centroid X pixel"], row_data["Centroid Y pixel"]
                        w, h = row_data["max caliper pixel"], row_data["min caliper pixel"]
                        label_str = row_data["class"]
                        # Sanity check
                        if pd.isna(w) or pd.isna(h) or w <= 1 or h <= 1 or w > 200 or h > 200:
                            continue
                        
                        scale_x = resize/W
                        scale_y = resize/H


                        x_min = max(x - h / 2, 0) * scale_x
                        y_min = max(y - h / 2, 0) * scale_y
                        x_max = min(x + h / 2, W) * scale_x
                        y_max = min(y + h / 2, H) * scale_y

                        if x_max <= x_min or y_max <= y_min:
                            continue

                        boxes.append([x_min, y_min, x_max, y_max])
                        labels.append(Function.parse_bcl6_status(label_str))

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


class CellFolderDatasetWithBlank(Dataset):
    """
    Dataset that includes tiles even if they have no cells.
    Used for evaluation to handle all tiles including empty ones.
    """
    def __init__(self, image_folder, csv_folder, cuts, resize = 256,transforms=None):
        self.tiles = []  # holds (PIL.Image, target_dict)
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

                    W, H = tile_img.size  # Width and height of tile

                    for _, row_data in in_tile.iterrows():
                        x, y = row_data["Centroid X pixel"], row_data["Centroid Y pixel"]
                        w, h = row_data["max caliper pixel"], row_data["min caliper pixel"]
                        label_str = row_data["class"]
                        # Sanity check
                        if pd.isna(w) or pd.isna(h) or w <= 1 or h <= 1 or w > 200 or h > 200:
                            continue
                        
                        scale_x = resize/W
                        scale_y = resize/H


                        x_min = max(x - h / 2, 0) * scale_x
                        y_min = max(y - h / 2, 0) * scale_y
                        x_max = min(x + h / 2, W) * scale_x
                        y_max = min(y + h / 2, H) * scale_y

                        if x_max <= x_min or y_max <= y_min:
                            continue

                        boxes.append([x_min, y_min, x_max, y_max])
                        # labels.append(Function.parse_bcl6_status(label_str))
                        labels.append(1)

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


# ============================================================================
# STEP 2: MODEL SETUP AND TRAINING
# ============================================================================

# Device configuration
device = 'cuda'

# Create your training dataset
dataset = CellFolderDataset(
    './Project/images','./Project/annotations',8,256,
    transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ]))

# Create alternative dataset with random crops
dataset2 = CellRandomDataset(8,
    './Project/images','./Project/annotations',
    transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ]))


def get_model(num_classes):
    """
    Create Faster R-CNN model with ResNet34 backbone.
    THIS IS YOUR EXACT WORKING MODEL - NO CHANGES!
    """
    # Load resnet34 backbone with frozen BatchNorm
    backbone = resnet34(weights='DEFAULT')
    backbone = torch.nn.Sequential(*list(backbone.children())[:-2])  # remove FC + pool
    backbone.out_channels = 512  # ResNet-34 last conv layer output

    # Define anchor generator for RPN
    anchor_generator = AnchorGenerator(
        sizes=((8, 16, 32, 64),),
        aspect_ratios=((0.5, 1.0, 2.0),) * 1
    )

    # ROI pooler for box head
    roi_pooler = MultiScaleRoIAlign(
        featmap_names=['0'],   # single feature map from the backbone
        output_size=7,         # standard output size for box heads
        sampling_ratio=2       # standard sampling ratio
    )

    # Create Faster R-CNN model
    model = FasterRCNN(
        backbone=backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
        box_detections_per_img=1000 
    )
    return model


def collate_fn(batch):
    """Custom collate function for DataLoader"""
    return tuple(zip(*batch))


# Create and load your trained model
model = get_model(3)
model.load_state_dict(torch.load("plswork2.pth", map_location="cuda"))
model.to(device)

# ============================================================================
# TRAINING CODE (commented out - your model is already trained)
# ============================================================================
'''
# Uncomment this section to train a new model

import torch
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

best = 1e9
if __name__ == '__main__':

    scaler = GradScaler()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.001)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    data_loader = DataLoader(dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)
    num_epochs = 15 
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        torch.cuda.empty_cache()  
        for images, targets in tqdm(data_loader,f"Epoch: {epoch}"):
            images = list(img.to(device) for img in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            total_loss = sum(loss for loss in loss_dict.values())
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            epoch_loss += total_loss.item()
        epoch_loss /= len(data_loader)
        if epoch_loss < best:
            best = epoch_loss
            torch.save(model.state_dict(), "plswork2.pth")
        print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {epoch_loss:.4f}")
        lr_scheduler.step()

    
    print("✅ Training Complete")
'''

# ============================================================================
# STEP 3: VISUALIZATION WITH BOUNDING BOXES (for single tiles)
# ============================================================================

def process_tile_with_prediction(tile_image, prediction,dataset , index, output_path, score_threshold=0.4):
    """
    Visualize model predictions on a tile image.
    Shows both predicted boxes and ground truth boxes.
    """
    # Convert image to numpy array
    img_array = np.array(tile_image)

    # Set up plot
    fig, ax = plt.subplots(1)
    ax.imshow(img_array)

    boxes = prediction['boxes'].cpu().detach().numpy()
    labels = prediction['labels'].cpu().detach().numpy()

    if 'scores' in prediction:
        scores = prediction['scores'].cpu().detach().numpy()
    else:
        scores = np.ones(len(boxes))  # default to 1 if no scores
    
    boxesR = dataset[index][1]['boxes'].cpu().detach().numpy()
    labelsR = dataset[index][1]['labels'].cpu().detach().numpy()

    # Draw ground truth boxes
    for box, label in zip(boxesR, labelsR):
        x1, y1, x2, y2 = box
        color = "yellow" if label == 1 else "green" if label == 2 else "white"
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
    
    # Draw predicted boxes
    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue

        x_min, y_min, x_max, y_max = box
        rect_w = x_max - x_min
        rect_h = y_max - y_min

        # Choose color based on label
        color = "red" if label == 1 else "blue" if label == 2 else "yellow"

        # Draw rectangle
        rect = patches.Rectangle((x_min, y_min), rect_w, rect_h,
                                 linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)

    plt.axis('off')
    plt.show()


# Example: Visualize predictions on tiles
'''
model.eval()
with torch.no_grad():
    for i in range(64):
        img, target = dataset[i]  # or any tile
        img_tensor = img.unsqueeze(0).to(device)

        pred = model(img_tensor)[0]
        
        process_tile_with_prediction(
            tile_image=transforms.ToPILImage()(img),  # convert tensor back to PIL
            prediction=pred,
            dataset=dataset,
            index=i,
            output_path="prediction_overlay.png"
        )
'''

# ============================================================================
# STEP 4: STITCHING - Reconstruct Full Images
# ============================================================================

# Load test dataset
testdataset = CellFolderDatasetWithBlank(
    './test/image','./test/csv',8,256,
    transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ]))


def overlay_tile_prediction(tile_image, prediction,dataset , index, score_threshold=0.4):
    """
    Create overlay of predictions and ground truth on a tile.
    Returns PIL Image ready to be stitched.
    """
    img_array = np.array(tile_image)
    fig, ax = plt.subplots()
    ax.imshow(img_array)

    boxes = prediction['boxes'].cpu().detach().numpy()
    labels = prediction['labels'].cpu().detach().numpy()
    scores = prediction.get('scores', torch.ones(len(boxes))).cpu().detach().numpy()

    boxesR = dataset[index][1]['boxes'].cpu().detach().numpy()
    labelsR = dataset[index][1]['labels'].cpu().detach().numpy()

    # Draw ground truth boxes
    for box, label in zip(boxesR, labelsR):
        x1, y1, x2, y2 = box
        color = "yellow" if label == 1 else "green" if label == 2 else "white"
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
    
    # Draw predicted boxes
    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue

        x1, y1, x2, y2 = box
        color = "red" if label == 1 else "blue" if label == 2 else "white"
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)

    ax.axis('off')

    # Save figure to memory buffer
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)

    buf.seek(0)
    overlayed_tile = Image.open(buf).convert("RGB")
    return overlayed_tile


# Stitch tiles back into full image
'''
model.load_state_dict(torch.load("plswork2.pth", map_location="cuda"))
model.to(device)

rows, cols = 8, 8
tile_size = 256  # match the resized tile dim
stitched = Image.new("RGB", (cols * tile_size, rows * tile_size))

model.eval()
with torch.no_grad():
    for i in range(1):
        for row in range(rows):
            for col in range(cols):
                idx = row * cols + col + i*64
                img_tensor, _ = testdataset[idx]
                img_tensor = img_tensor.unsqueeze(0).to(device)

                pred = model(img_tensor)[0]
                tile_pil = transforms.ToPILImage()(img_tensor.squeeze().cpu())
                overlayed_tile = overlay_tile_prediction(tile_pil, pred, dataset = testdataset, index = idx)

                # Resize just in case
                overlayed_tile = overlayed_tile.resize((tile_size, tile_size))
                stitched.paste(overlayed_tile, (col * tile_size, row * tile_size))
        stitched.show()
'''


# ============================================================================
# STEP 5: EVALUATION METRICS
# ============================================================================

from torchvision.ops import box_iou
from tqdm import tqdm

def evaluate_model(model, dataset, iou_threshold=0.5, score_threshold=0.5, device='cuda'):
    """
    Evaluate model performance using Precision, Recall, and F1 Score.
    
    Args:
        model: Trained model
        dataset: Test dataset
        iou_threshold: IoU threshold for matching predictions to ground truth
        score_threshold: Score threshold for predictions
        device: Device to run on
    
    Returns:
        tuple: (precision, recall, f1)
    """
    model.eval()
    total_gt = 0
    total_pred = 0
    correct = 0
    print(device)
    with torch.no_grad():
        for img, target in tqdm(dataset, desc="Evaluating"):
            image = img.unsqueeze(0).to(device)
            prediction = model(image)[0]

            # Filter predictions by score
            pred_boxes = prediction['boxes'][prediction['scores'] >= score_threshold].to(device)
            pred_labels = prediction['labels'][prediction['scores'] >= score_threshold].to(device)
            gt_boxes = target['boxes'].to(device)
            gt_labels = target['labels'].to(device)

            total_gt += len(gt_boxes)
            total_pred += len(pred_boxes)

            if len(pred_boxes) == 0 or len(gt_boxes) == 0:
                continue

            ious = box_iou(pred_boxes, gt_boxes)  # shape: [num_preds, num_gts]
            for pred_idx in range(len(pred_boxes)):
                iou_values = ious[pred_idx]
                max_iou, gt_idx = torch.max(iou_values, dim=0)
                if max_iou >= iou_threshold and pred_labels[pred_idx] == gt_labels[gt_idx]:
                    correct += 1
                    ious[:, gt_idx] = 0  # avoid matching same GT box twice

    precision = correct / total_pred if total_pred > 0 else 0
    recall = correct / total_gt if total_gt > 0 else 0
    f1 = 2 * precision * recall / (precision + recall + 1e-6)

    print(f"\n✅ Evaluation Results:")
    print(f" - Total Ground Truth Boxes: {total_gt}")
    print(f" - Total Predicted Boxes:   {total_pred}")
    print(f" - Correct Matches:         {correct}")
    print(f" - Precision: {precision:.4f}")
    print(f" - Recall:    {recall:.4f}")
    print(f" - F1 Score:  {f1:.4f}")
    return precision, recall, f1


# Run evaluation
model.load_state_dict(torch.load("plswork2.pth", map_location="cuda"))
model.to(device)

testdataset = CellFolderDatasetWithBlank(
    './test/image','./test/csv',8,256,
    transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ]))

evaluate_model(model,testdataset,score_threshold=0.35,iou_threshold=0.4)


# ============================================================================
# END OF WORKFLOW
# ============================================================================
# 
# This is your complete working code with comments added.
# All the logic is EXACTLY the same as your original project.py file.
# 
# To use different sections:
# 1. Uncomment the training section to train a new model
# 2. Uncomment the visualization section to see predictions on tiles
# 3. Uncomment the stitching section to reconstruct full images
# 4. The evaluation runs by default at the end
# 
# Your exact workflow preserved: Dataset → Model → Stitching → Evaluation
# ============================================================================


