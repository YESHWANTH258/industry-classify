# 🚀 Setup Guide - Universal Quality Detection

This guide will help you set up and run the project correctly.

## 📋 Prerequisites

- **Python 3.8 or higher** (Python 3.11.8 recommended)
- **pip** (Python package installer)
- **Git** (optional, if cloning from repository)
- **CUDA-capable GPU** (optional, for faster processing)

## 🛠️ Step-by-Step Setup

### Step 1: Navigate to Project Directory

Open your terminal/command prompt and navigate to the project directory:

```bash
cd Universal-Quality-Detection
```

### Step 2: Set Up Virtual Environment (Recommended)

#### Option A: Use Existing Virtual Environment

If you already have a `venv` folder, activate it:

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

#### Option B: Create New Virtual Environment

If you don't have a virtual environment or want to create a fresh one:

**Windows:**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

Install all required packages from `requirements.txt`:

```bash
pip install -r requirements.txt
```

**Note:** This will install:
- `opencv-python` - Image/video processing
- `tensorflow` - Deep learning framework
- `keras` - High-level neural network API
- `ultralytics` - YOLOv8 implementation
- `streamlit` - Web app framework
- `torch` - PyTorch (automatically installed with ultralytics)

**Installation may take 5-10 minutes** depending on your internet speed.

### Step 4: Verify Model Files

Ensure all model files are present:

**YOLO Models** (in `object_detection_model/` folder):
- ✅ `best_candle.pt`
- ✅ `best_capsule.pt`
- ✅ `best_cashew.pt`
- ✅ `best_fryums.pt`

**CNN Models** (in `classification_model/` folder):
- ✅ `candle_classify_25_cnn.h5`
- ✅ `capsule_classify_25_cnn.h5`
- ✅ `cashew_classify_25_cnn.h5`
- ✅ `fryums_classify_25_cnn.h5`

### Step 5: Run the Application

Start the Streamlit app:

```bash
streamlit run app.py
```

The app will automatically open in your default web browser at `http://localhost:8501`

If it doesn't open automatically, you can manually navigate to the URL shown in the terminal.

## 🎯 Using the Application

1. **Select Model**: Choose the product type (capsule, candle, cashew, or fryums) from the dropdown
2. **Upload Video**: Click "Browse files" and select a video file (mp4, avi, or mov format)
3. **Wait for Processing**: The app will process the video frame by frame
4. **View Results**: 
   - See frames with bounding boxes displayed in real-time
   - Red boxes = Defective items
   - Green boxes = Good/Non-defective items
   - Final processed video will be displayed at the bottom

## ⚠️ Troubleshooting

### Issue: "ModuleNotFoundError" or "No module named 'X'"

**Solution:** Make sure you've activated the virtual environment and installed all dependencies:
```bash
pip install -r requirements.txt
```

### Issue: "CUDA out of memory" or CUDA-related errors

**Solution:** The app automatically falls back to CPU if CUDA is not available. If you have CUDA but get memory errors:
- Close other GPU-intensive applications
- Process shorter videos
- The app already processes every 2nd frame to reduce load

### Issue: "Model not found" error

**Solution:** Verify that all model files exist in the correct directories:
- `object_detection_model/best_*.pt`
- `classification_model/*_classify_25_cnn.h5`

### Issue: Video processing is slow

**Solution:** This is normal for video processing. The app:
- Processes every 2nd frame (frame_skip = 2)
- Reduces resolution by 50%
- Uses CPU if GPU is not available

For faster processing, use shorter videos or a GPU-enabled system.

### Issue: Streamlit command not found

**Solution:** Make sure Streamlit is installed:
```bash
pip install streamlit
```

Or use Python module syntax:
```bash
python -m streamlit run app.py
```

### Issue: Port 8501 already in use

**Solution:** Streamlit will automatically try the next available port, or you can specify a different port:
```bash
streamlit run app.py --server.port 8502
```

## 📝 Quick Start Commands (Windows PowerShell)

```powershell
# Navigate to project
cd Universal-Quality-Detection

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install dependencies (if not already installed)
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## 📝 Quick Start Commands (Linux/Mac)

```bash
# Navigate to project
cd Universal-Quality-Detection

# Activate virtual environment
source venv/bin/activate

# Install dependencies (if not already installed)
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

## 🔍 Verification Checklist

Before running, ensure:
- [ ] Python 3.8+ is installed
- [ ] Virtual environment is activated
- [ ] All dependencies are installed (`pip list` to verify)
- [ ] All model files are present
- [ ] You're in the `Universal-Quality-Detection` directory
- [ ] No other applications are using port 8501

## 💡 Tips

1. **First Run**: The first time you run the app, models will be loaded and cached. This may take 30-60 seconds.

2. **Model Selection**: Make sure to select the correct model type that matches your video content.

3. **Video Format**: Supported formats are MP4, AVI, and MOV. For best results, use MP4.

4. **Performance**: 
   - GPU: Faster processing (if available)
   - CPU: Slower but works on any system
   - The app automatically detects and uses the best available option

5. **Output**: The processed video is saved as `output_video.mp4` in the project directory.

## 🆘 Need Help?

If you encounter any issues not covered here:
1. Check the terminal/console for error messages
2. Verify all model files are present
3. Ensure all dependencies are installed correctly
4. Try creating a fresh virtual environment

---

**Happy Coding! 🎉**

