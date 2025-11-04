"""
Image stitching script for reconstructing full images with predictions.

This script takes predictions on 8×8 tiles and stitches them back together
into a single full-resolution image with bounding boxes overlaid.

Usage:
    python stitch.py --model_path ./plswork2.pth --image_path ./images/image.png --output_path ./stitched.png
"""

import os
import sys
import io
import torch
import argparse
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from torchvision import transforms

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import load_model
from src.datasets import CellFolderDatasetWithBlank


def overlay_tile_prediction(tile_image, prediction, ground_truth=None, score_threshold=0.4):
    """
    Create an overlay of predictions on a tile image.
    
    Args:
        tile_image: PIL Image of the tile
        prediction: Model prediction dict with 'boxes', 'labels', 'scores'
        ground_truth: Optional ground truth dict
        score_threshold: Minimum score to display
    
    Returns:
        PIL Image with overlays
    """
    img_array = np.array(tile_image)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img_array)
    
    # Draw ground truth boxes (if provided)
    if ground_truth is not None and len(ground_truth['boxes']) > 0:
        boxes_gt = ground_truth['boxes'].cpu().detach().numpy()
        labels_gt = ground_truth['labels'].cpu().detach().numpy()
        
        for box, label in zip(boxes_gt, labels_gt):
            x1, y1, x2, y2 = box
            color = "yellow" if label == 1 else "green" if label == 2 else "white"
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                     linewidth=2, edgecolor=color, facecolor='none',
                                     linestyle='--')  # Dashed for ground truth
            ax.add_patch(rect)
    
    # Draw predicted boxes
    boxes = prediction['boxes'].cpu().detach().numpy()
    labels = prediction['labels'].cpu().detach().numpy()
    scores = prediction.get('scores', torch.ones(len(boxes))).cpu().detach().numpy()
    
    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue
        
        x1, y1, x2, y2 = box
        color = "red" if label == 1 else "blue" if label == 2 else "cyan"
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                 linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
    
    ax.axis('off')
    
    # Save to memory buffer
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, dpi=100)
    plt.close(fig)
    
    buf.seek(0)
    overlayed_tile = Image.open(buf).convert("RGB")
    return overlayed_tile


def stitch_image_with_predictions(model, image_path, csv_path, device, 
                                   score_threshold=0.4, tile_size=256):
    """
    Process an image in 8×8 tiles and stitch back together with predictions.
    
    Args:
        model: Trained model
        image_path: Path to input image
        csv_path: Path to CSV annotations (optional)
        device: Device to run on
        score_threshold: Score threshold for predictions
        tile_size: Size of each tile (default 256)
    
    Returns:
        PIL Image: Stitched result
    """
    # Load image
    image = Image.open(image_path)
    img_width, img_height = image.size
    
    rows, cols = 8, 8
    tile_w = img_width // cols
    tile_h = img_height // rows
    
    # Create blank canvas
    stitched = Image.new("RGB", (cols * tile_size, rows * tile_size))
    
    transform = transforms.Compose([
        transforms.Resize((tile_size, tile_size)),
        transforms.ToTensor(),
    ])
    
    model.eval()
    with torch.no_grad():
        for row in range(rows):
            for col in range(cols):
                # Extract tile
                left = col * tile_w
                upper = row * tile_h
                right = left + tile_w
                lower = upper + tile_h
                
                tile = image.crop((left, upper, right, lower))
                tile_tensor = transform(tile).unsqueeze(0).to(device)
                
                # Run prediction
                pred = model(tile_tensor)[0]
                
                # Create overlay
                tile_pil = transforms.ToPILImage()(tile_tensor.squeeze().cpu())
                overlayed_tile = overlay_tile_prediction(tile_pil, pred, 
                                                         score_threshold=score_threshold)
                
                # Resize and paste
                overlayed_tile = overlayed_tile.resize((tile_size, tile_size))
                stitched.paste(overlayed_tile, (col * tile_size, row * tile_size))
    
    return stitched


def stitch_from_dataset(model, dataset, device, num_images=1, 
                       score_threshold=0.4, tile_size=256):
    """
    Stitch tiles from a dataset back into full images.
    
    Args:
        model: Trained model
        dataset: Dataset containing tiles
        device: Device to run on
        num_images: Number of full images to reconstruct
        score_threshold: Score threshold
        tile_size: Tile size
    
    Returns:
        list of PIL Images
    """
    rows, cols = 8, 8
    stitched_images = []
    
    model.eval()
    with torch.no_grad():
        for img_idx in range(num_images):
            stitched = Image.new("RGB", (cols * tile_size, rows * tile_size))
            
            for row in range(rows):
                for col in range(cols):
                    idx = img_idx * 64 + row * cols + col
                    
                    if idx >= len(dataset):
                        break
                    
                    img_tensor, target = dataset[idx]
                    img_tensor = img_tensor.unsqueeze(0).to(device)
                    
                    # Predict
                    pred = model(img_tensor)[0]
                    
                    # Convert tensor to PIL
                    tile_pil = transforms.ToPILImage()(img_tensor.squeeze().cpu())
                    
                    # Overlay with ground truth
                    overlayed_tile = overlay_tile_prediction(tile_pil, pred, target,
                                                             score_threshold=score_threshold)
                    
                    # Paste into canvas
                    overlayed_tile = overlayed_tile.resize((tile_size, tile_size))
                    stitched.paste(overlayed_tile, (col * tile_size, row * tile_size))
            
            stitched_images.append(stitched)
    
    return stitched_images


def main():
    parser = argparse.ArgumentParser(description='Stitch image tiles with predictions')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model')
    parser.add_argument('--image_path', type=str,
                        help='Path to input image (for single image mode)')
    parser.add_argument('--data_dir', type=str, default='.',
                        help='Data directory (for dataset mode)')
    parser.add_argument('--output_path', type=str, default='./stitched_output.png',
                        help='Output path for stitched image')
    parser.add_argument('--num_images', type=int, default=1,
                        help='Number of images to stitch (dataset mode)')
    parser.add_argument('--score_threshold', type=float, default=0.4,
                        help='Score threshold for predictions')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--num_classes', type=int, default=3,
                        help='Number of classes')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.model_path}")
    model = load_model(args.model_path, args.num_classes, device)
    print("Model loaded successfully")
    
    if args.image_path:
        # Single image mode
        print(f"\nProcessing single image: {args.image_path}")
        
        csv_path = args.image_path.replace('.png', '.png.csv')
        if not os.path.exists(csv_path):
            csv_path = None
        
        stitched = stitch_image_with_predictions(
            model, args.image_path, csv_path, device,
            score_threshold=args.score_threshold
        )
        
        stitched.save(args.output_path)
        print(f"✅ Stitched image saved to {args.output_path}")
        
    else:
        # Dataset mode
        print(f"\nProcessing dataset from {args.data_dir}")
        
        image_dir = os.path.join(args.data_dir, 'images')
        csv_dir = os.path.join(args.data_dir, 'annotations')
        
        if not os.path.exists(image_dir):
            print(f"Error: Image directory not found: {image_dir}")
            sys.exit(1)
        
        dataset = CellFolderDatasetWithBlank(
            image_dir, csv_dir, cuts=8, resize=256,
            transforms=transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
            ])
        )
        
        print(f"Dataset loaded: {len(dataset)} tiles")
        
        stitched_images = stitch_from_dataset(
            model, dataset, device, 
            num_images=args.num_images,
            score_threshold=args.score_threshold
        )
        
        # Save each stitched image
        for idx, stitched in enumerate(stitched_images):
            if args.num_images == 1:
                output_path = args.output_path
            else:
                base, ext = os.path.splitext(args.output_path)
                output_path = f"{base}_{idx}{ext}"
            
            stitched.save(output_path)
            print(f"✅ Saved stitched image {idx+1} to {output_path}")


if __name__ == '__main__':
    main()


