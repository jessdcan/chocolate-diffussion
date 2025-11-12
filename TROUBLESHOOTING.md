# Troubleshooting Guide

Common issues and solutions for the Chocolate Product Image Generation pipeline.

---

## Installation Issues

### Problem: `pip install` fails with "No matching distribution found"

**Possible causes:**
- Python version too old
- CUDA version incompatible
- Package not available for your platform

**Solutions:**
1. Check Python version: `python --version` (need 3.10+)
2. Upgrade pip: `pip install --upgrade pip`
3. Install PyTorch first with correct CUDA version:
   ```bash
   # For CUDA 11.8
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

   # For CUDA 12.1
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

   # For CPU only (not recommended)
   pip install torch torchvision
   ```
4. Then install other requirements: `pip install -r requirements.txt`

### Problem: `bitsandbytes` installation fails on Windows

**Solution:**
1. Install from pre-built wheel:
   ```bash
   pip install https://github.com/jllllll/bitsandbytes-windows-webui/releases/download/wheels/bitsandbytes-0.41.1-py3-none-win_amd64.whl
   ```
2. Or skip 8-bit optimization and set `use_8bit_adam = False` in training config

### Problem: `xformers` installation fails

**Solutions:**
1. Install compatible version for your CUDA:
   ```bash
   pip install xformers==0.0.23.post1 --index-url https://download.pytorch.org/whl/cu118
   ```
2. Or disable xformers and training will still work (slightly slower)

---

## Dataset Issues

### Problem: "No images found in directory"

**Check:**
1. Images are in the correct directory
2. File extensions are supported (.jpg, .jpeg, .png, .webp)
3. Files aren't corrupted (try opening them)

**Solution:**
```bash
# Validate your dataset
python prepare_dataset.py --input ./training_data --dry-run
```

### Problem: "Only X images found. Minimum is 10"

**Solution:**
Add more images to your dataset. Quality is important:
- Take additional photos if possible
- Ensure new images match the style of existing ones
- Don't artificially increase count by duplicating images

### Problem: "Resolution too low: 256x256 (min 512x512)"

**Solution:**
Use higher resolution images:
1. Re-export from original source at higher resolution
2. Or remove low-res images from dataset
3. Minimum acceptable: 512x512
4. Recommended: 1024x1024 or higher

### Problem: Images have different styles/quality

**Solution:**
- Remove outlier images that don't match the majority
- Ensure consistent lighting and photography style
- Use `prepare_dataset.py --dry-run` to check for warnings

---

## Training Issues

### Problem: "CUDA out of memory"

**Solutions (in order of effectiveness):**

1. **Reduce batch size:**
   ```python
   train_batch_size = 1  # Already at minimum in default config
   ```

2. **Reduce resolution:**
   ```python
   resolution = 768  # Down from 1024
   ```

3. **Enable gradient checkpointing (already enabled):**
   ```python
   gradient_checkpointing = True
   ```

4. **Clear GPU cache before training:**
   ```python
   import torch
   torch.cuda.empty_cache()
   ```

5. **Close other GPU applications:**
   - Close other Jupyter notebooks
   - Close games or GPU-accelerated apps
   - Check GPU usage: `nvidia-smi`

6. **Use Google Colab:**
   - Free T4 GPU with 16GB VRAM
   - No local setup needed

### Problem: Training is very slow (hours instead of minutes)

**Check:**
1. **Verify GPU is being used:**
   ```python
   import torch
   print(torch.cuda.is_available())  # Should be True
   print(torch.cuda.get_device_name(0))  # Should show your GPU
   ```

2. **If using CPU:** Switch to GPU (Colab, local GPU, or cloud)

3. **If using GPU but still slow:**
   - Ensure `xformers` is installed and enabled
   - Check `enable_xformers = True` in config
   - Reduce `max_train_steps` if needed

**Expected times:**
- T4 GPU: ~15 minutes for 500 steps
- A100 GPU: ~5 minutes for 500 steps
- CPU: Several hours (not recommended)

### Problem: Loss is not decreasing or stays high

**Possible causes:**
1. **Learning rate too low:**
   ```python
   learning_rate = 2e-4  # Increase from 1e-4
   ```

2. **Dataset issues:**
   - Images too different from each other
   - Low quality images
   - Wrong instance prompt

3. **Not enough training:**
   ```python
   max_train_steps = 800  # Increase from 500
   ```

**How to check:**
- Loss should decrease from ~0.1-0.3 to ~0.01-0.05
- If loss stays >0.1 after 200 steps, something is wrong
- If loss goes to 0 very quickly, you may be overfitting

### Problem: Training crashes or freezes

**Solutions:**
1. Restart kernel and try again
2. Clear GPU memory: `torch.cuda.empty_cache()`
3. Check available disk space (need ~10GB)
4. Update drivers and CUDA
5. Try on Google Colab

### Problem: "Cannot load pretrained model"

**Solutions:**
1. **Check internet connection** (model downloads from HuggingFace)
2. **Wait and retry** (servers may be slow)
3. **Manually download:**
   ```bash
   # Download to cache first
   python -c "from diffusers import DiffusionPipeline; DiffusionPipeline.from_pretrained('stabilityai/stable-diffusion-xl-base-1.0')"
   ```
4. **Use HuggingFace token** if needed (for gated models)

---

## Inference Issues

### Problem: Generated images don't match training style

**Solutions:**

1. **Increase LoRA scale:**
   ```python
   lora_scale = 1.0  # Maximum influence
   ```

2. **Use instance identifier in prompt:**
   ```python
   # ✅ Good
   prompt = "a photo of chocobrand chocolate bar..."

   # ❌ Bad (missing identifier)
   prompt = "a photo of chocolate bar..."
   ```

3. **Check model loaded correctly:**
   ```python
   # Verify LoRA weights exist
   import os
   print(os.listdir("./chocolate-lora-model"))
   # Should show .safetensors or .bin files
   ```

4. **Train longer:**
   - If model seems undertrained, increase `max_train_steps` to 800-1000

### Problem: Images are blurry or low quality

**Solutions:**

1. **Increase inference steps:**
   ```python
   num_inference_steps = 50  # Up from 30
   ```

2. **Increase guidance scale:**
   ```python
   guidance_scale = 8.5  # Up from 7.5
   ```

3. **Check training data quality:**
   - If training images were low quality, outputs will be too
   - Retrain with higher quality dataset

4. **Use better scheduler:**
   ```python
   from diffusers import DPMSolverMultistepScheduler
   pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
   ```

### Problem: Model ignores parts of the prompt

**Solutions:**

1. **Increase guidance scale:**
   ```python
   guidance_scale = 9.0  # Higher = follows prompt more closely
   ```

2. **Improve prompt specificity:**
   ```python
   # ✅ Specific
   "a photo of chocobrand premium dark chocolate bar with embossed
   gold wrapper, on white marble surface, studio lighting"

   # ❌ Vague
   "chocobrand chocolate bar"
   ```

3. **Use negative prompts:**
   ```python
   negative_prompt = "blurry, low quality, wrong colors, incorrect style"
   ```

4. **Try different seeds:**
   ```python
   # Generate multiple versions
   for seed in [42, 123, 456, 789]:
       image = generate_image(prompt, seed=seed)
   ```

### Problem: Generated images too similar to training images

**This is overfitting. Solutions:**

1. **Reduce LoRA scale:**
   ```python
   lora_scale = 0.7  # Down from 1.0
   ```

2. **Retrain with fewer steps:**
   ```python
   max_train_steps = 300  # Down from 500
   ```

3. **Add more variety to dataset:**
   - Include more diverse training images
   - Different angles, backgrounds, contexts

### Problem: "Model not found" error

**Check:**
1. LoRA path is correct:
   ```python
   LORA_MODEL_PATH = "./chocolate-lora-model"  # Adjust as needed
   ```

2. Model files exist:
   ```bash
   ls -la ./chocolate-lora-model/
   # Should show .safetensors or .bin files
   ```

3. You've completed training:
   - Run training notebook first
   - Ensure training saved successfully

### Problem: Inference is very slow

**Solutions:**

1. **Verify GPU usage:**
   ```python
   print(pipe.device)  # Should show 'cuda'
   ```

2. **Enable optimizations:**
   ```python
   pipe.enable_xformers_memory_efficient_attention()
   pipe.enable_vae_slicing()
   pipe.enable_vae_tiling()
   ```

3. **Reduce inference steps:**
   ```python
   num_inference_steps = 20  # Faster but lower quality
   ```

4. **Use faster schedulers:**
   ```python
   from diffusers import LCMScheduler
   pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
   num_inference_steps = 8  # Much faster with LCM
   ```

---

## Google Colab Specific Issues

### Problem: Session disconnects during training

**Solutions:**
1. Keep Colab tab active
2. Run this code to prevent timeout:
   ```python
   # Install colab_stay_alive
   !pip install colabcode
   ```
3. Save checkpoints frequently (already enabled in config)
4. Use Colab Pro for longer sessions

### Problem: Cannot upload dataset to Colab

**Solutions:**

1. **Use Google Drive:**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')

   # Point to your dataset in Drive
   DATASET_DIR = "/content/drive/MyDrive/chocolate_images"
   ```

2. **Use smaller images:**
   - Compress before upload
   - Reduce resolution to 1024x1024

3. **Upload as zip:**
   ```python
   # Upload zip file
   from google.colab import files
   uploaded = files.upload()

   # Extract
   !unzip chocolate_images.zip -d ./training_data
   ```

### Problem: Colab runs out of disk space

**Solutions:**
1. Delete cached models:
   ```bash
   !rm -rf ~/.cache/huggingface
   ```
2. Use smaller LoRA rank (already at 4, which is small)
3. Don't save too many checkpoints

---

## Windows-Specific Issues

### Problem: Path errors with backslashes

**Solution:**
Use forward slashes or raw strings:
```python
# ✅ Good
path = Path("C:/Users/name/training_data")
path = Path(r"C:\Users\name\training_data")

# ❌ Bad
path = "C:\Users\name\training_data"  # \n \t are escape chars
```

### Problem: "Access denied" errors

**Solutions:**
1. Run as administrator
2. Check antivirus isn't blocking
3. Use directory outside Program Files
4. Check file/folder permissions

---

## General Tips

### Getting Best Results

1. **Start with defaults:**
   - Use recommended parameters first
   - Only adjust if needed

2. **Validate dataset:**
   ```bash
   python prepare_dataset.py --input ./my_images --dry-run
   ```

3. **Monitor training:**
   - Loss should decrease steadily
   - Check validation images if enabled

4. **Experiment with prompts:**
   - Try multiple variations
   - Use different seeds
   - Adjust guidance scale

5. **Iterate:**
   - Generate → Review → Adjust → Generate again

### When to Retrain

Retrain your model if:
- Generated images don't match your style at all
- You have significantly more/better training data
- You want to change the product category
- Original training had issues

### When to Adjust Inference

Adjust inference parameters if:
- Style is close but needs tweaking (change `lora_scale`)
- Quality needs improvement (increase `num_inference_steps`)
- Prompt adherence issues (adjust `guidance_scale`)
- Need different variations (change `seed`)

---

## Still Having Issues?

1. **Check error messages carefully:**
   - Read the full error trace
   - Google specific error messages
   - Check HuggingFace forums

2. **Verify environment:**
   ```python
   import torch
   import diffusers
   import transformers

   print(f"PyTorch: {torch.__version__}")
   print(f"CUDA available: {torch.cuda.is_available()}")
   print(f"Diffusers: {diffusers.__version__}")
   print(f"Transformers: {transformers.__version__}")
   ```

3. **Try minimal example:**
   ```bash
   python quick_generate.py --prompt "a photo of chocobrand chocolate"
   ```

4. **Start fresh:**
   - Restart kernel/session
   - Clear GPU cache
   - Reinstall dependencies if needed

5. **Use Google Colab:**
   - Pre-configured environment
   - Free GPU access
   - Fewer compatibility issues

---

## Error Messages Dictionary

| Error Message | Meaning | Solution |
|--------------|---------|----------|
| "CUDA out of memory" | GPU RAM full | Reduce batch size or resolution |
| "No module named 'X'" | Package not installed | `pip install X` |
| "Model not found" | Can't download/locate model | Check internet, verify path |
| "RuntimeError: mat1 and mat2 shapes" | Dimension mismatch | Usually code bug, restart kernel |
| "Connection refused" | Can't reach servers | Check internet, try again later |
| "Killed" | Out of system RAM | Close other apps, reduce memory usage |

---

**Remember:** Most issues have simple solutions. Start with the basics (restart, check paths, verify GPU) before trying complex fixes!
