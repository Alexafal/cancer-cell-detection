# Troubleshooting Guide

## ❌ Error: "Image or annotation directory not found!"

### Problem
You see this error:
```
Error: Image or annotation directory not found!
Expected: ./images, ./annotations
```

### Solution

**You must run the scripts from the project root directory!**

#### ✅ CORRECT Way:

```bash
# Step 1: Navigate to the project directory FIRST
cd "Google AI Accelerator/Cancer Cell Project Final"

# Step 2: Then run the script
python3 src/train.py --epochs 15 --batch_size 8
```

#### ❌ WRONG Way:

```bash
# Don't run from a different directory!
python3 "Google AI Accelerator/Cancer Cell Project Final/src/train.py"
```

### Why This Happens

The scripts look for `images/` and `annotations/` folders relative to your **current working directory**, not relative to the script location.

If you run:
- From project root (`Cancer Cell Project Final/`) → ✅ Finds `./images/` and `./annotations/`
- From parent directory → ❌ Looks in wrong place

### Quick Check

Run this to see where you are:
```bash
pwd
ls -la | grep -E "images|annotations"
```

You should see:
```
drwx------  images
drwxrwxrwx  annotations
```

If you don't see those folders, **navigate to the project directory first**:
```bash
cd "Google AI Accelerator/Cancer Cell Project Final"
```

## 🔧 Alternative: Specify Full Path

If you really need to run from a different directory, use the full path:

```bash
python3 src/train.py \
    --data_dir "/Users/alexafal/Library/Mobile Documents/com~apple~CloudDocs/Coding_Files/Google AI Accelerator/Cancer Cell Project Final" \
    --epochs 15
```

But it's much easier to just `cd` to the project directory first!

## ✅ Complete Working Example

```bash
# 1. Navigate to project
cd "/Users/alexafal/Library/Mobile Documents/com~apple~CloudDocs/Coding_Files/Google AI Accelerator/Cancer Cell Project Final"

# 2. Verify you're in the right place
pwd
# Should output: .../Cancer Cell Project Final

# 3. Check folders exist
ls images/ | head -3
ls annotations/ | head -3

# 4. Now run training
python3 src/train.py --epochs 15 --batch_size 8
```

## 📍 Summary

**Always remember:**
1. Navigate to project directory FIRST
2. THEN run the Python scripts
3. Scripts look for folders relative to your current location

```bash
cd "Google AI Accelerator/Cancer Cell Project Final"  # ← Do this first!
python3 src/train.py --epochs 15                       # ← Then run this
```


