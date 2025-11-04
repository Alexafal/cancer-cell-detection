"""
Evaluation script for cancer cell detection model.

Usage:
    python evaluate.py --model_path ./checkpoints/best_model.pth --data_dir ./data
"""

import os
import sys
import torch
import argparse
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import transforms
from torchvision.ops import box_iou

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.datasets import CellFolderDatasetWithBlank, collate_fn
from src.models import load_model


def evaluate_model(model, dataset, iou_threshold=0.5, score_threshold=0.5, device='cuda'):
    """
    Evaluate model performance using precision, recall, and F1 score.
    
    Args:
        model: Trained model
        dataset: Test dataset
        iou_threshold: IoU threshold for matching predictions to ground truth
        score_threshold: Score threshold for predictions
        device: Device to run evaluation on
    
    Returns:
        tuple: (precision, recall, f1)
    """
    model.eval()
    total_gt = 0
    total_pred = 0
    correct = 0
    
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
            
            # Calculate IoU
            ious = box_iou(pred_boxes, gt_boxes)
            
            # Match predictions to ground truth
            for pred_idx in range(len(pred_boxes)):
                iou_values = ious[pred_idx]
                max_iou, gt_idx = torch.max(iou_values, dim=0)
                
                if max_iou >= iou_threshold and pred_labels[pred_idx] == gt_labels[gt_idx]:
                    correct += 1
                    ious[:, gt_idx] = 0  # avoid matching same GT box twice
    
    precision = correct / total_pred if total_pred > 0 else 0
    recall = correct / total_gt if total_gt > 0 else 0
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    
    print(f"\n{'='*50}")
    print(f"EVALUATION RESULTS")
    print(f"{'='*50}")
    print(f"Total Ground Truth Boxes:  {total_gt}")
    print(f"Total Predicted Boxes:     {total_pred}")
    print(f"Correct Matches:           {correct}")
    print(f"{'='*50}")
    print(f"Precision:                 {precision:.4f}")
    print(f"Recall:                    {recall:.4f}")
    print(f"F1 Score:                  {f1:.4f}")
    print(f"{'='*50}")
    
    return precision, recall, f1


def main():
    parser = argparse.ArgumentParser(description='Evaluate cancer cell detection model')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--data_dir', type=str, default='.',
                        help='Directory containing images and annotations folders')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--num_classes', type=int, default=3,
                        help='Number of classes')
    parser.add_argument('--iou_threshold', type=float, default=0.5,
                        help='IoU threshold for evaluation')
    parser.add_argument('--score_threshold', type=float, default=0.5,
                        help='Score threshold for predictions')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataset
    # NOTE: Update paths based on your actual data structure
    # For now, this assumes the same structure as training data
    print("\n⚠️  WARNING: Update data paths in evaluate.py based on your test data structure")
    print("   Currently using training data structure for demonstration\n")
    
    image_dir = os.path.join(args.data_dir, 'images')
    csv_dir = os.path.join(args.data_dir, 'annotations')
    
    if not os.path.exists(image_dir) or not os.path.exists(csv_dir):
        print(f"Error: Image or annotation directory not found!")
        print(f"Expected: {image_dir}, {csv_dir}")
        sys.exit(1)
    
    dataset = CellFolderDatasetWithBlank(
        image_dir, csv_dir, cuts=8, resize=256,
        transforms=transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])
    )
    
    print(f"Test dataset size: {len(dataset)}")
    
    # Load model
    print(f"Loading model from {args.model_path}")
    model = load_model(args.model_path, args.num_classes, device)
    print("Model loaded successfully\n")
    
    # Evaluate
    evaluate_model(model, dataset, args.iou_threshold, args.score_threshold, device)


if __name__ == '__main__':
    main()

