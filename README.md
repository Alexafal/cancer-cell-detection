# Cancer Cell Detection & Segmentation Project

A deep learning project for automated detection and classification of cancer cells in histopathology images using Faster R-CNN with ResNet34 backbone.

**Google AI Accelerator Program | National University Hospital (NUH) Dataset**

---

## 🎯 Project Overview

This project implements object detection to identify and classify cancer cells in microscopy images based on BCL6 status using PyTorch and Faster R-CNN.

### Key Features
- 🔬 **Cancer Cell Detection**: Automated detection in high-resolution microscopy images
- 🏷️ **BCL6 Classification**: Multi-class classification (BCL6+, BCL6-, Unknown)
- 🧩 **Image Stitching**: Reconstruct full images from 8×8 tile predictions
- 📊 **Evaluation Metrics**: Precision, Recall, and F1 score

---

## 📁 Project Structure

```
Cancer Cell Project Final/
├── src/                          # Organized source code (for GitHub)
│   ├── datasets.py              # Dataset classes
│   ├── models.py                # Model architecture
│   ├── utils.py                 # Utility functions
│   ├── train.py                 # Training script
│   ├── inference.py             # Inference script
│   ├── evaluate.py              # Evaluation script
│   └── stitch.py                # Image stitching script
│
├── cancer_cell_detection.py    # Complete working code (single file)
├── Function.py                   # Helper functions
│
├── docs/                         # Documentation (reference guides)
├── legacy/                       # Original experimental scripts
│
├── .gitignore                    # Protects confidential data
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

**Note:** Confidential data folders (`images/`, `annotations/`, model weights) are excluded from Git.

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to project
cd "Cancer Cell Project Final"

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Setup

⚠️ **IMPORTANT**: This project uses confidential NUH data (not included in repo).

Your data should be organized as:
```
images/          # Cancer cell images (.png)
annotations/     # CSV files with cell coordinates
```

### 3. Run the Complete Workflow

**Option A: Use the single comprehensive file**
```python
python3 cancer_cell_detection.py
```

**Option B: Use modular scripts**

**Step 1: Train the model**
```bash
python3 src/train.py --epochs 15 --batch_size 8
```

**Step 2: Run inference**
```bash
python3 src/inference.py \
    --model_path ./plswork2.pth \
    --image_path ./images/your_image.png \
    --output_path ./result.png
```

**Step 3: Stitch full image**
```bash
python3 src/stitch.py \
    --model_path ./plswork2.pth \
    --image_path ./images/your_image.png \
    --output_path ./stitched_result.png
```

**Step 4: Evaluate performance**
```bash
python3 src/evaluate.py \
    --model_path ./plswork2.pth \
    --score_threshold 0.35 \
    --iou_threshold 0.4
```

---

## 🏗️ Model Architecture

- **Backbone**: ResNet34 (pre-trained on ImageNet)
- **Detection**: Faster R-CNN
- **Anchor Sizes**: (8, 16, 32, 64)
- **Aspect Ratios**: (0.5, 1.0, 2.0)
- **ROI Pooling**: MultiScaleRoIAlign (7×7 output)
- **Classes**: 3 (Background, BCL6+, BCL6-)

---

## 📊 Dataset

### Dataset Classes

1. **CellRandomDataset**: Random crops for data augmentation
2. **CellFolderDataset**: Systematic 8×8 grid tiles
3. **CellFolderDatasetWithBlank**: Includes tiles with no cells

### Data Format

CSV annotations include:
- `Centroid X pixel`: Cell center X coordinate
- `Centroid Y pixel`: Cell center Y coordinate
- `max caliper pixel`: Maximum cell dimension
- `min caliper pixel`: Minimum cell dimension
- `class`: Cell type (e.g., "BCL6 +", "BCL6 -")

---

## 🎨 Visualization

### Color Coding

**Predictions (solid lines):**
- 🔴 Red = BCL6+ cells
- 🔵 Blue = BCL6- cells
- 🟡 Yellow = Unknown

**Ground Truth (dashed lines):**
- 🟡 Yellow = BCL6+ cells
- 🟢 Green = BCL6- cells
- ⚪ White = Unknown

---

## ⚙️ Configuration

### Training Parameters
- Optimizer: AdamW (lr=0.001)
- Scheduler: StepLR (step_size=3, gamma=0.5)
- Batch size: 8 (adjustable)
- Epochs: 15 (recommended)
- Image resize: 256×256

### Hardware Requirements
- **CPU**: Works, but slow (~15 hours for 15 epochs)
- **GPU**: Recommended (~2 hours for 15 epochs)
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 500MB for checkpoints

---

## 📈 Results

The model achieves:
- Precision: ~0.66
- Recall: ~0.30
- F1 Score: ~0.41

*(Based on evaluation with IoU=0.4, score_threshold=0.35)*

---

## 🔒 Data Privacy & Security

### ⚠️ CONFIDENTIAL DATA PROTECTION

This repository does **NOT** contain:
- ❌ Patient images (NUH cancer cell images)
- ❌ Annotation data (CSV files)
- ❌ Trained model weights (.pth files)
- ❌ Test datasets

**These files are protected by `.gitignore` and remain on your local computer only.**

### What's Included
- ✅ Source code (Python scripts)
- ✅ Documentation
- ✅ Configuration files
- ✅ Training/inference/evaluation scripts

---

## 🛠️ Usage Examples

### Train a New Model
```bash
python3 src/train.py \
    --epochs 15 \
    --batch_size 8 \
    --output_dir ./checkpoints
```

### Run Inference on Single Tile
```bash
python3 src/inference.py \
    --model_path ./plswork2.pth \
    --image_path ./images/sample.png \
    --output_path ./output.png
```

### Stitch Full Image (8×8 tiles)
```bash
python3 src/stitch.py \
    --model_path ./plswork2.pth \
    --image_path ./images/sample.png \
    --output_path ./stitched.png \
    --score_threshold 0.4
```

### Evaluate Model Performance
```bash
python3 src/evaluate.py \
    --model_path ./plswork2.pth \
    --score_threshold 0.35 \
    --iou_threshold 0.4
```

---

## 📚 Documentation

- **docs/QUICKSTART.md** - Quick start guide
- **docs/HOW_TO_RUN.md** - Detailed usage instructions
- **docs/TRAINING_TIME_GUIDE.md** - Training time estimates
- **docs/TROUBLESHOOTING.md** - Common issues and solutions
- **docs/SAFE_GITHUB_PUSH.md** - How to push to GitHub safely

---

## 🔧 Development

### File Organization

**Main Code:**
- `cancer_cell_detection.py` - Complete workflow in one file (your original code)
- `src/` - Modular organization (same functionality, split into modules)

**Choose Your Preference:**
- Use `cancer_cell_detection.py` for quick iteration
- Use `src/` modules for professional/collaborative projects

Both produce identical results!

---

## ⚡ Quick Commands

```bash
# Quick test (1 epoch)
python3 src/train.py --epochs 1 --batch_size 4

# Full training (overnight)
python3 src/train.py --epochs 15 --batch_size 8

# Evaluate existing model
python3 src/evaluate.py --model_path ./plswork2.pth

# Visualize predictions
python3 src/stitch.py --model_path ./plswork2.pth \
    --image_path ./images/sample.png \
    --output_path ./result.png
```

---

## 📦 Dependencies

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
pandas>=2.0.0
Pillow>=10.0.0
matplotlib>=3.7.0
tqdm>=4.65.0
```

Install with: `pip install -r requirements.txt`

---

## 🤝 Contributing

This is a research project. When contributing:
1. Follow existing code structure
2. Add docstrings to new functions
3. Ensure `.gitignore` excludes sensitive data
4. Test before committing

---

## 📝 License & Ethics

⚠️ **Important**: This project involves medical data. Always comply with:
- Medical research ethics
- Data protection regulations
- Patient privacy laws
- Institutional agreements

**The code is for research purposes only.**

---

## 🙏 Acknowledgments

- **National University Hospital (NUH)** for providing the dataset
- **Google AI Accelerator Program** for training and resources
- **PyTorch/torchvision** teams for the deep learning framework

---

## 📧 Contact

For questions about this project, please contact the maintainer.

---

## ⚠️ Important Notes

1. **Data not included**: You must provide your own dataset
2. **Model weights separate**: Store trained models separately (not in repo)
3. **GPU recommended**: Training on CPU takes 15+ hours
4. **Ethics compliance**: Follow all medical research guidelines

---

**Status**: ✅ Verified and tested  
**Version**: 1.0.0  
**Last Updated**: November 2024
