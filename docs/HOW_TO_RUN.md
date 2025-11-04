# How to Run the Programs Yourself

This guide shows you exactly how to run each program in the Cancer Cell Detection project.

## 📋 Prerequisites

1. **Python 3.8+** installed
2. **Terminal/Command Prompt** access
3. **Navigate to project directory**:
   ```bash
   cd "Google AI Accelerator/Cancer Cell Project Final"
   ```

## 🚀 Quick Commands

### 1. Training a Model

**Basic training (15 epochs):**
```bash
python3 src/train.py \
    --epochs 15 \
    --batch_size 8 \
    --output_dir ./checkpoints
```
*(Note: `--data_dir .` is now the default, so you don't need to specify it)*

**Adjust parameters:**
```bash
python3 src/train.py \
    --data_dir . \
    --epochs 20 \
    --batch_size 4 \
    --num_classes 3 \
    --output_dir ./my_models
```

**What happens:**
- Loads images from `./images/` and `./annotations/`
- Creates 1,650 training tiles (8×8 grid per image)
- Trains for specified epochs
- Saves best model to `./checkpoints/best_model.pth`
- Shows loss per epoch

### 2. Running Inference

**Single image inference:**
```bash
python3 src/inference.py \
    --model_path ./plswork2.pth \
    --image_path ./images/NUH_A3_211024_Core_1_1_A.png \
    --output_path ./output.png \
    --score_threshold 0.5
```

**With custom settings:**
```bash
python3 src/inference.py \
    --model_path ./plswork2.pth \
    --image_path ./images/NUH_A3_211024_Core_1_2_B.png \
    --output_path ./result.png \
    --score_threshold 0.35 \
    --overlap_ratio 0.3
```

**What happens:**
- Loads your trained model
- Processes the image with sliding window
- Detects cancer cells
- Saves visualization with bounding boxes to output file

### 3. Evaluating the Model

**Evaluate on test data:**
```bash
python3 src/evaluate.py \
    --model_path ./plswork2.pth \
    --data_dir . \
    --iou_threshold 0.5 \
    --score_threshold 0.5
```

**What happens:**
- Loads model and test dataset
- Compares predictions vs ground truth
- Calculates Precision, Recall, F1 score
- Shows detailed metrics

### 4. Stitching Full Images

**Reconstruct full image from tiles:**
```bash
python3 src/stitch.py \
    --model_path ./plswork2.pth \
    --image_path ./images/NUH_A3_211024_Core_1_1_A.png \
    --output_path ./stitched_result.png \
    --score_threshold 0.4
```

**Or process from dataset:**
```bash
python3 src/stitch.py \
    --model_path ./plswork2.pth \
    --data_dir . \
    --num_images 3 \
    --output_path ./stitched.png
```

**What happens:**
- Divides image into 8×8 tiles
- Runs inference on each tile
- Overlays bounding boxes (predictions + ground truth)
- Stitches tiles back into full image
- Saves complete visualization

## 📝 Step-by-Step Examples

### Example 1: Train a New Model from Scratch

```bash
# Step 1: Navigate to project
cd "Google AI Accelerator/Cancer Cell Project Final"

# Step 2: Start training
python3 src/train.py --data_dir . --epochs 15 --batch_size 8

# Step 3: Wait for training to complete
# You'll see output like:
# Epoch [1/15] Loss: 2.3456
# Epoch [2/15] Loss: 1.8234
# ...
# ✅ Training Complete

# Step 4: Find your model at ./checkpoints/best_model.pth
```

### Example 2: Test Your Trained Model

```bash
# Use the model you just trained
python3 src/inference.py \
    --model_path ./checkpoints/best_model.pth \
    --image_path ./images/NUH_A3_211024_Core_1_1_A.png \
    --output_path ./my_result.png

# Open the result:
open ./my_result.png  # Mac
# or
start ./my_result.png  # Windows
```

### Example 3: Evaluate Model Performance

```bash
python3 src/evaluate.py \
    --model_path ./plswork2.pth \
    --data_dir .

# You'll see output like:
# ==================================================
# EVALUATION RESULTS
# ==================================================
# Total Ground Truth Boxes:  10741
# Total Predicted Boxes:     4869
# Correct Matches:           3232
# ==================================================
# Precision:                 0.6638
# Recall:                    0.3009
# F1 Score:                  0.4141
# ==================================================
```

## 🔧 Interactive Python Testing

You can also run Python code directly to test components:

### Test Dataset Loading
```bash
python3 << 'EOF'
from src.datasets import CellFolderDataset
from torchvision import transforms

dataset = CellFolderDataset(
    './images', './annotations', cuts=8, resize=256,
    transforms=transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
)

print(f"Dataset size: {len(dataset)} tiles")
img, target = dataset[0]
print(f"First tile has {len(target['boxes'])} cells")
EOF
```

### Test Model Creation
```bash
python3 << 'EOF'
from src.models import get_model

model = get_model(num_classes=3)
print(f"Model created: {type(model).__name__}")
print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")
EOF
```

### Test Inference on One Tile
```bash
python3 << 'EOF'
import torch
from src.models import load_model
from src.datasets import CellFolderDataset
from torchvision import transforms

# Load model
model = load_model('plswork2.pth', num_classes=3, device='cpu')

# Load dataset
dataset = CellFolderDataset(
    './images', './annotations', cuts=8, resize=256,
    transforms=transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
)

# Run inference
model.eval()
with torch.no_grad():
    img, target = dataset[0]
    img_tensor = img.unsqueeze(0)
    prediction = model(img_tensor)[0]

print(f"Detections: {len(prediction['boxes'])}")
print(f"High confidence (>0.5): {(prediction['scores'] > 0.5).sum().item()}")
EOF
```

## ⚙️ Command Line Options

### Training Options (`train.py`)
| Option | Description | Default |
|--------|-------------|---------|
| `--data_dir` | Directory with images/annotations | `.` (current dir) |
| `--epochs` | Number of training epochs | `15` |
| `--batch_size` | Batch size | `8` |
| `--device` | Device (cuda/cpu) | `cuda` |
| `--num_classes` | Number of classes | `3` |
| `--output_dir` | Where to save models | `./checkpoints` |

### Inference Options (`inference.py`)
| Option | Description | Default |
|--------|-------------|---------|
| `--model_path` | Path to model checkpoint | Required |
| `--image_path` | Input image path | Required |
| `--output_path` | Output visualization path | `./output.png` |
| `--score_threshold` | Min confidence score | `0.5` |
| `--overlap_ratio` | Tile overlap ratio | `0.25` |

### Evaluation Options (`evaluate.py`)
| Option | Description | Default |
|--------|-------------|---------|
| `--model_path` | Path to model checkpoint | Required |
| `--data_dir` | Test data directory | `.` (current dir) |
| `--iou_threshold` | IoU threshold | `0.5` |
| `--score_threshold` | Score threshold | `0.5` |

## 🐛 Troubleshooting

### "No such file or directory"
Make sure you're in the project directory:
```bash
cd "Google AI Accelerator/Cancer Cell Project Final"
pwd  # Should show the project path
```

### "ModuleNotFoundError: No module named 'torch'"
Install dependencies:
```bash
pip3 install -r requirements.txt
```

### "CUDA out of memory"
Reduce batch size:
```bash
python3 src/train.py --batch_size 2  # Instead of 8
```

### "No images found"
Check that images are in the right place:
```bash
ls images/  # Should show .png files
ls annotations/  # Should show .csv files
```

## 💡 Pro Tips

### 1. Quick Test with Small Batch
```bash
# Test training with just 1 epoch
python3 src/train.py --epochs 1 --batch_size 2
```

### 2. Check Model Output
```bash
# See what arguments a script accepts
python3 src/train.py --help
python3 src/inference.py --help
python3 src/evaluate.py --help
```

### 3. Run in Background (Long Training)
```bash
# Run training in background
nohup python3 src/train.py --epochs 50 > training.log 2>&1 &

# Check progress
tail -f training.log
```

### 4. Test on Different Images
```bash
# Loop through all images
for img in images/*.png; do
    python3 src/inference.py \
        --model_path ./plswork2.pth \
        --image_path "$img" \
        --output_path "./results/$(basename $img)"
done
```

## 🎯 Common Workflows

### Workflow 1: Quick Test
```bash
# 1. Test if everything works
python3 src/train.py --epochs 1 --batch_size 2

# 2. Run inference on one image
python3 src/inference.py \
    --model_path ./checkpoints/best_model.pth \
    --image_path ./images/NUH_A3_211024_Core_1_1_A.png \
    --output_path test.png
```

### Workflow 2: Full Training & Evaluation
```bash
# 1. Train for real
python3 src/train.py --epochs 20 --batch_size 8

# 2. Evaluate performance
python3 src/evaluate.py --model_path ./checkpoints/best_model.pth

# 3. Test on sample image
python3 src/inference.py \
    --model_path ./checkpoints/best_model.pth \
    --image_path ./images/NUH_A3_211024_Core_1_2_B.png \
    --output_path final_result.png
```

### Workflow 3: Compare Models
```bash
# Evaluate old model
python3 src/evaluate.py --model_path ./plswork2.pth

# Evaluate new model
python3 src/evaluate.py --model_path ./checkpoints/best_model.pth

# Compare results!
```

## 📊 Understanding Output

### Training Output
```
Epoch [1/15] Loss: 2.5432
✓ Saved best model (loss: 2.5432)
Epoch [2/15] Loss: 1.8765
✓ Saved best model (loss: 1.8765)
...
✅ Training Complete
```
**Best model** is automatically saved when loss improves.

### Inference Output
```
Using device: cpu
Loading model from ./plswork2.pth
Model loaded successfully
Loading image from ./images/NUH_A3_211024_Core_1_1_A.png
Running inference...
Initial detections: 249
After deduplication: 187
After filtering (threshold=0.5): 64
Saving visualization to ./output.png
✅ Inference complete
```

### Evaluation Output
```
==================================================
EVALUATION RESULTS
==================================================
Total Ground Truth Boxes:  10741
Total Predicted Boxes:     4869
Correct Matches:           3232
==================================================
Precision:                 0.6638
Recall:                    0.3009
F1 Score:                  0.4141
==================================================
```

## 🚀 You're Ready!

Pick a command from above and try it out. Start with the quick test, then move to full training. All the programs are tested and working! 

Need help? Check:
- `README.md` - Complete documentation
- `QUICKSTART.md` - Fast start guide
- `TEST_RESULTS.md` - What I tested for you

Happy coding! 🎉

