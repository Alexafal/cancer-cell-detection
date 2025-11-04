"""
Inference script for cancer cell detection model.

Usage:
    python inference.py --model_path ./checkpoints/best_model.pth --image_path ./data/test_image.png
"""

import os
import sys
import torch
import argparse
import math
import numpy as np
from torchvision import transforms
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import load_model
from src.utils import visualize_predictions, deduplicate_boxes


def infer_with_overlap_and_edge_filtering(
    image,
    model,
    device,
    transform,
    overlap_ratio=0.25,
    edge_margin_ratio=0.10
):
    """
    Perform inference on full image using sliding window with overlap.
    
    Args:
        image: PIL Image
        model: Trained model
        device: Device to run inference on
        transform: Image transforms
        overlap_ratio: Overlap between tiles
        edge_margin_ratio: Margin from edges to filter boxes
    
    Returns:
        tuple: (boxes, scores) in global image coordinates
    """
    model.eval()
    image = image.convert("RGB")
    W, H = image.size
    
    # Base tile size (1/8th of image in each direction)
    tile_w, tile_h = W // 8, H // 8
    
    # Stride between tiles = tile size × (1 - overlap)
    stride_w = int(tile_w * (1 - overlap_ratio))
    stride_h = int(tile_h * (1 - overlap_ratio))
    
    # How many tiles to fully cover the image with overlap
    tiles_x = math.ceil((W - tile_w) / stride_w) + 1
    tiles_y = math.ceil((H - tile_h) / stride_h) + 1
    
    all_boxes = []
    all_scores = []
    
    for row in range(tiles_y):
        for col in range(tiles_x):
            left = col * stride_w
            top = row * stride_h
            right = min(left + tile_w, W)
            bottom = min(top + tile_h, H)
            
            tile = image.crop((left, top, right, bottom))
            input_tensor = transform(tile).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(input_tensor)[0]
            
            for box, score in zip(output['boxes'], output['scores']):
                box = box.cpu()
                score = score.item()
                
                # Get centroid of box
                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                
                # Check if centroid is too close to edge (in tile-local coordinates)
                local_cx = cx
                local_cy = cy
                margin_x = tile_w * edge_margin_ratio
                margin_y = tile_h * edge_margin_ratio
                
                if (local_cx < margin_x or local_cx > (right - left - margin_x) or
                    local_cy < margin_y or local_cy > (bottom - top - margin_y)):
                    continue  # discard box near tile edge
                
                # Map to full image coordinates
                global_x1 = x1 + left
                global_y1 = y1 + top
                global_x2 = x2 + left
                global_y2 = y2 + top
                
                all_boxes.append([global_x1.item(), global_y1.item(), global_x2.item(), global_y2.item()])
                all_scores.append(score)
    
    return all_boxes, all_scores


def main():
    parser = argparse.ArgumentParser(description='Run inference on cancer cell images')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--image_path', type=str, required=True,
                        help='Path to input image')
    parser.add_argument('--output_path', type=str, default='./output.png',
                        help='Path to save visualization')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--num_classes', type=int, default=3,
                        help='Number of classes')
    parser.add_argument('--score_threshold', type=float, default=0.5,
                        help='Score threshold for detections')
    parser.add_argument('--overlap_ratio', type=float, default=0.25,
                        help='Overlap ratio between tiles')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.model_path}")
    model = load_model(args.model_path, args.num_classes, device)
    print("Model loaded successfully")
    
    # Load and process image
    print(f"Loading image from {args.image_path}")
    image = Image.open(args.image_path)
    
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor()
    ])
    
    # Run inference with overlap
    print("Running inference...")
    boxes, scores = infer_with_overlap_and_edge_filtering(
        image, model, device, transform, overlap_ratio=args.overlap_ratio
    )
    print(f"Initial detections: {len(boxes)}")
    
    # Deduplicate boxes
    boxes, scores = deduplicate_boxes(boxes, scores, distance_threshold=20)
    print(f"After deduplication: {len(boxes)}")
    
    # Filter by score threshold
    filtered_boxes = [b for b, s in zip(boxes, scores) if s >= args.score_threshold]
    filtered_scores = [s for s in scores if s >= args.score_threshold]
    print(f"After filtering (threshold={args.score_threshold}): {len(filtered_boxes)}")
    
    # Create prediction dict for visualization
    prediction = {
        'boxes': torch.tensor(filtered_boxes),
        'labels': torch.ones(len(filtered_boxes), dtype=torch.long),  # All cells
        'scores': torch.tensor(filtered_scores)
    }
    
    # Visualize results
    print(f"Saving visualization to {args.output_path}")
    visualize_predictions(image, prediction, save_path=args.output_path)
    print("✅ Inference complete")


if __name__ == '__main__':
    main()


