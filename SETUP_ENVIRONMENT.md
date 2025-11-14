# Setting Up Python 3.10 Environment for Chocolate DreamBooth

Your current Python 3.14 is too new for ML libraries. Here's how to set up Python 3.10.

---

## Option A: Using Conda (Recommended)

### 1. Install Miniconda (if you don't have it)
Download from: https://docs.conda.io/en/latest/miniconda.html

### 2. Create Python 3.10 Environment
```bash
# Open your terminal and run:
conda create -n chocolate python=3.10 -y
```

### 3. Activate Environment
```bash
conda activate chocolate
```

### 4. Install Jupyter
```bash
pip install jupyter ipykernel
python -m ipykernel install --user --name=chocolate
```

### 5. Install Dependencies
```bash
cd C:\Users\jess.dworcan\Development\chocolate-diffussion
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers transformers accelerate peft huggingface-hub
pip install pillow safetensors ipywidgets matplotlib
```

### 6. Launch Jupyter
```bash
jupyter notebook
```

### 7. In Jupyter
- Open `chocolate_dreambooth_training_clean.ipynb`
- Click **Kernel → Change Kernel → chocolate**
- Skip Step 2 (already installed!)
- Start from Step 3

---

## Option B: Using venv (Built-in Python)

### 1. Install Python 3.10
Download from: https://www.python.org/downloads/release/python-31011/

During installation:
- ✅ Check "Add Python to PATH"
- ✅ Check "Install for all users"

### 2. Create Virtual Environment
```bash
cd C:\Users\jess.dworcan\Development\chocolate-diffussion
python3.10 -m venv chocolate_env
```

### 3. Activate Environment
```bash
# Windows CMD
chocolate_env\Scripts\activate.bat

# Windows PowerShell
chocolate_env\Scripts\Activate.ps1

# Git Bash
source chocolate_env/Scripts/activate
```

### 4. Install Jupyter
```bash
pip install jupyter
```

### 5. Install Dependencies
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers transformers accelerate peft huggingface-hub
pip install pillow safetensors ipywidgets matplotlib
```

### 6. Launch Jupyter
```bash
jupyter notebook
```

### 7. In Jupyter
- Open `chocolate_dreambooth_training_clean.ipynb`
- Skip Step 2 (already installed!)
- Start from Step 3

---

## Quick Commands Reference

### Conda
```bash
# Activate environment
conda activate chocolate

# Deactivate
conda deactivate

# Delete environment (if needed)
conda env remove -n chocolate
```

### venv
```bash
# Activate
chocolate_env\Scripts\activate

# Deactivate
deactivate
```

---

## Verify Installation

After setup, run this to verify:

```bash
python --version  # Should show Python 3.10.x
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

You should see:
```
Python 3.10.x
PyTorch: 2.x.x+cu121
CUDA: True
```

---

## Troubleshooting

### "conda: command not found"
- Restart terminal after installing Miniconda
- Or add to PATH manually

### "Python 3.10 not found"
- Make sure you installed Python 3.10 specifically
- Check: `python3.10 --version`

### CUDA not available
- Make sure you have NVIDIA GPU
- Install CUDA drivers from NVIDIA website
- Check: `nvidia-smi` in terminal

---

## What Next?

Once environment is set up:
1. ✅ Activate environment
2. ✅ Launch Jupyter
3. ✅ Open `chocolate_dreambooth_training_clean.ipynb`
4. ✅ Run from Step 3 (skip installation)
5. 🚀 Start training!

---

**Recommended:** Use **Conda** (Option A) - it's more reliable for ML work and easier to manage.
