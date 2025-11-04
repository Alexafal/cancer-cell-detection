"""
Training script for cancer cell detection model.

Usage:
    python train.py --data_dir ./data --epochs 15 --batch_size 8
"""

import os
import sys
import torch
import argparse
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from torchvision import transforms

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.datasets import CellFolderDataset, collate_fn
from src.models import get_model


def train_model(model, train_loader, num_epochs, device, output_dir='./checkpoints'):
    """
    Train the Faster R-CNN model.
    
    Args:
        model: Faster R-CNN model
        train_loader: DataLoader for training data
        num_epochs: Number of training epochs
        device: Device to train on
        output_dir: Directory to save checkpoints
    """
    os.makedirs(output_dir, exist_ok=True)
    
    scaler = GradScaler()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.001)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        torch.cuda.empty_cache()
        
        for images, targets in tqdm(train_loader, desc=f"Epoch: {epoch+1}/{num_epochs}"):
            images = list(img.to(device) for img in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            optimizer.zero_grad()
            loss_dict = model(images, targets)
            total_loss = sum(loss for loss in loss_dict.values())
            total_loss.backward()
            optimizer.step()
            
            epoch_loss += total_loss.item()
        
        epoch_loss /= len(train_loader)
        
        # Save best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            checkpoint_path = os.path.join(output_dir, 'best_model.pth')
            torch.save(model.state_dict(), checkpoint_path)
            print(f"✓ Saved best model (loss: {best_loss:.4f})")
        
        print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {epoch_loss:.4f}")
        lr_scheduler.step()
    
    print("✅ Training Complete")
    return model


def main():
    parser = argparse.ArgumentParser(description='Train cancer cell detection model')
    parser.add_argument('--data_dir', type=str, default='.',
                        help='Directory containing images and annotations folders')
    parser.add_argument('--epochs', type=int, default=15,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size for training')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    parser.add_argument('--num_classes', type=int, default=3,
                        help='Number of classes')
    parser.add_argument('--output_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataset
    image_dir = os.path.join(args.data_dir, 'images')
    csv_dir = os.path.join(args.data_dir, 'annotations')
    
    if not os.path.exists(image_dir) or not os.path.exists(csv_dir):
        print(f"Error: Image or annotation directory not found!")
        print(f"Expected: {image_dir}, {csv_dir}")
        sys.exit(1)
    
    dataset = CellFolderDataset(
        image_dir, csv_dir, cuts=8, resize=256,
        transforms=transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Create dataloader
    train_loader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        collate_fn=collate_fn
    )
    
    # Create model
    model = get_model(args.num_classes)
    model.to(device)
    print(f"Model created with {args.num_classes} classes")
    
    # Train
    train_model(model, train_loader, args.epochs, device, args.output_dir)


if __name__ == '__main__':
    main()

