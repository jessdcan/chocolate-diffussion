# Quick Start Guide

Get up and running with chocolate product image generation in 3 steps!

---

## Prerequisites

- 10-15 high-quality images of your chocolate products
- Google Colab account (free) OR local GPU (NVIDIA with 16GB+ VRAM)
- 30 minutes of time

---

## Step 1: Prepare Your Images (5 minutes)

### What you need:
- **10-15 photos** of your branded chocolates
- **Good quality**: Sharp, well-lit, professional looking
- **Consistent style**: Similar product category
- **Various angles**: Different views and contexts

### Quick validation:

```bash
# Clone or download this repository
cd chocolate-diffussion

# Install dependencies
pip install pillow

# Check your images
python prepare_dataset.py --input /path/to/your/images --dry-run
```

**If validation passes**, prepare the dataset:

```bash
python prepare_dataset.py --input /path/to/your/images --output ./training_data
```

### Using Google Colab?
Skip the command line and upload images directly in the training notebook (Step 2).

---

## Step 2: Train Your Model (15 minutes)

### Option A: Google Colab (Recommended for beginners)

1. **Upload notebook to Google Drive:**
   - Download `chocolate_dreambooth_training.ipynb` from this repo
   - Upload to your Google Drive

2. **Open with Google Colab:**
   - Right-click the notebook → Open with → Google Colaboratory

3. **Enable GPU:**
   - Click `Runtime` → `Change runtime type`
   - Select `T4 GPU`
   - Click `Save`

4. **Upload your images:**
   - Run the first few cells until you reach "Upload Your Images"
   - Click the folder icon on the left
   - Upload your 10-15 training images

5. **Customize your instance prompt:**
   ```python
   instance_prompt: str = "a photo of chocobrand chocolate product"
   ```
   Replace `chocobrand` with your unique identifier (e.g., `luxchoc`, `artisanchoc`, `mycompanychoc`)

6. **Run all cells:**
   - Click `Runtime` → `Run all`
   - Wait ~15 minutes
   - Monitor progress in the output

7. **Download your trained model:**
   - After training completes, download the `chocolate-lora-model.zip` file
   - Extract it locally for inference

### Option B: Local Machine (If you have a GPU)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start Jupyter:**
   ```bash
   jupyter notebook chocolate_dreambooth_training.ipynb
   ```

3. **Upload images** to `./training_data/`

4. **Customize instance prompt** (see above)

5. **Run all cells** and wait ~15 minutes

### What to expect:
- First run downloads ~7GB of SDXL model (one-time)
- Training takes ~15 minutes on T4 GPU
- Output: `chocolate-lora-model/` directory with ~3MB of weights
- Loss should decrease from ~0.1-0.3 to ~0.01-0.05

---

## Step 3: Generate Images (5 minutes)

### Option A: Quick Command Line Test

```bash
python quick_generate.py \
  --prompt "a photo of chocobrand chocolate bar with elegant gold wrapper on marble surface" \
  --output my_first_chocolate.png \
  --seed 42
```

Replace `chocobrand` with the identifier you used in training.

### Option B: Jupyter Notebook (More control)

1. **Open inference notebook:**
   ```bash
   jupyter notebook chocolate_inference.ipynb
   ```

2. **Update LoRA path** (if needed):
   ```python
   LORA_MODEL_PATH = "./chocolate-lora-model"
   ```

3. **Generate your first image:**
   ```python
   prompt = "a photo of chocobrand chocolate bar with blue and silver wrapper on marble"
   image = generate_image(prompt, seed=42)
   ```

4. **Experiment with variations:**
   - Change wrapper colors
   - Try different backgrounds
   - Adjust lighting descriptions
   - Use different seeds for variety

### Quick prompt templates:

**Luxury style:**
```
"a photo of chocobrand premium chocolate bar with burgundy and gold wrapper,
on silk fabric, luxury style, professional photography"
```

**Modern minimalist:**
```
"a photo of chocobrand chocolate bar with white minimalist wrapper,
on marble surface, clean modern style, studio lighting"
```

**Organic artisan:**
```
"a photo of chocobrand artisan chocolate with kraft paper wrapper,
on wooden board, natural rustic style, soft lighting"
```

---

## Next Steps

### Explore More Features

1. **Batch generation:**
   ```python
   # Generate multiple variations at once
   prompts = [
       "chocobrand chocolate with red wrapper...",
       "chocobrand chocolate with blue wrapper...",
       "chocobrand chocolate with green wrapper...",
   ]
   images = batch_generate(prompts)
   ```

2. **Template-based generation:**
   ```python
   # Use pre-defined style templates
   image = use_template(
       "luxury",
       product="chocolate truffle",
       colors="purple and gold",
       background="velvet fabric"
   )
   ```

3. **Seed exploration:**
   ```python
   # Find the perfect variation
   images, seeds = generate_with_seed_variation(
       prompt,
       base_seed=100,
       num_variations=4
   )
   ```

### Fine-tune Your Results

**If images don't match your style:**
- Increase `lora_scale` to 1.0
- Retrain with more steps (800-1000)
- Check your instance identifier is in prompts

**If images are blurry:**
- Increase `num_inference_steps` to 40-50
- Increase `guidance_scale` to 8-9
- Check training data quality

**If model ignores prompts:**
- Increase `guidance_scale` to 9-10
- Be more specific in prompts
- Try different seeds

---

## Common First-Time Issues

### ❌ "No images found"
**Fix:** Check images are in `training_data/` directory with extensions .jpg, .png, or .webp

### ❌ "CUDA out of memory"
**Fix:** Use Google Colab or reduce `resolution` to 768 in training config

### ❌ Training is very slow
**Fix:** Verify GPU is enabled. Check: `torch.cuda.is_available()` should return `True`

### ❌ Generated images don't look like my chocolates
**Fix:**
1. Make sure you're using your instance identifier in prompts
2. Increase `lora_scale` to 1.0
3. Train longer (800-1000 steps)

### ❌ "Model not found"
**Fix:** Complete training first! The model only exists after running the training notebook.

---

## Tips for Best Results

### Dataset:
- ✅ Use 12-15 high-quality, consistent images
- ✅ Include variety in angles and lighting
- ✅ Keep backgrounds clean and simple
- ❌ Avoid blurry, dark, or heavily filtered photos
- ❌ Don't mix very different product types

### Training:
- ✅ Use the default parameters first
- ✅ Watch the loss decrease during training
- ✅ Save your trained model
- ❌ Don't interrupt training mid-way
- ❌ Don't train for too long (overfitting)

### Generation:
- ✅ Always use your instance identifier
- ✅ Be specific and descriptive in prompts
- ✅ Try multiple seeds to find best results
- ✅ Experiment with different parameters
- ❌ Don't expect perfect results on first try
- ❌ Don't forget negative prompts

---

## Complete Example Workflow

Here's a real example from start to finish:

### 1. Dataset (10 minutes)
- Collected 12 photos of artisan chocolate bars
- All images 1024x1024, well-lit, various angles
- Saved to `./my_chocolate_photos/`

### 2. Validation
```bash
python prepare_dataset.py --input ./my_chocolate_photos --dry-run
# Output: "12 images found - optimal range!" ✓
```

### 3. Preparation
```bash
python prepare_dataset.py --input ./my_chocolate_photos --output ./training_data
# Output: "12 images prepared" ✓
```

### 4. Training (Google Colab, 15 minutes)
- Opened `chocolate_dreambooth_training.ipynb` in Colab
- Enabled T4 GPU
- Set instance prompt: `"a photo of artisanchoc chocolate bar"`
- Uploaded 12 images from `training_data/`
- Ran all cells
- Downloaded `chocolate-lora-model.zip`

### 5. First Generation
```bash
python quick_generate.py \
  --prompt "a photo of artisanchoc chocolate bar with dark blue wrapper and gold text, on white marble, elegant professional photography" \
  --seed 42 \
  --output blue_chocolate.png
```

Result: Beautiful photorealistic chocolate bar with blue wrapper! ✨

### 6. More Variations
```python
# In inference notebook
colors = ["red and gold", "green and silver", "purple and rose gold"]

for color in colors:
    image = generate_branded_product(
        product_type="chocolate bar",
        wrapper_colors=color,
        wrapper_style="elegant premium",
        background="marble surface"
    )
    image.save(f"chocolate_{color.replace(' ', '_')}.png")
```

Result: 3 beautiful variations for different brand campaigns! 🎨

---

## Resources

- **Full documentation:** [README.md](README.md)
- **Dataset guide:** [DATASET_PREPARATION_GUIDE.md](DATASET_PREPARATION_GUIDE.md)
- **Troubleshooting:** [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
- **Training notebook:** `chocolate_dreambooth_training.ipynb`
- **Inference notebook:** `chocolate_inference.ipynb`

---

## Getting Help

**Something not working?**

1. Check [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
2. Review error messages carefully
3. Try Google Colab if local setup has issues
4. Open an issue on GitHub with:
   - What you're trying to do
   - What error you're getting
   - Your environment (OS, GPU, Python version)

---

## That's It!

You should now have:
- ✅ A trained LoRA model (~3MB)
- ✅ Your first generated chocolate images
- ✅ Understanding of the workflow

**Time to create amazing branded chocolate visuals!** 🍫✨

Happy generating!
