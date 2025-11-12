# Chocolate Product Image Generation with SDXL DreamBooth LoRA

Fine-tune SDXL to generate photorealistic branded chocolate products using DreamBooth LoRA.

## Overview

This repository provides a complete pipeline for:
- **Training**: Fine-tune SDXL on your branded chocolate product images (~15 minutes)
- **Generation**: Create new product images with custom brand designs
- **Production**: High-quality, commercially-ready chocolate product photography

### Key Features

- ⚡ **Fast training**: ~15 minutes on T4 GPU
- 💾 **Small model**: ~3MB LoRA weights
- 🎨 **High quality**: Photorealistic, commercial-grade outputs
- 🔄 **Flexible**: Maintain product style while swapping brand elements
- 📦 **Complete**: Dataset prep, training, and inference notebooks included

---

## Quick Start

### 1. Prepare Your Dataset

Collect 10-15 high-quality images of your branded chocolate products:

```bash
# Validate your images
python prepare_dataset.py --input ./my_images --dry-run

# Prepare dataset for training
python prepare_dataset.py --input ./my_images --output ./training_data
```

See [DATASET_PREPARATION_GUIDE.md](DATASET_PREPARATION_GUIDE.md) for detailed guidelines.

### 2. Train Your Model

Open `chocolate_dreambooth_training.ipynb` in Jupyter:

```bash
jupyter notebook chocolate_dreambooth_training.ipynb
```

Or use Google Colab for free GPU access:
1. Upload the notebook to Google Drive
2. Open with Google Colab
3. Enable GPU: Runtime → Change runtime type → T4 GPU
4. Follow the notebook instructions

**Training time**: ~15 minutes on T4 GPU

### 3. Generate New Products

Open `chocolate_inference.ipynb` and start generating:

```python
# Example: Generate chocolate with custom brand
generate_branded_product(
    product_type="chocolate bar",
    wrapper_colors="blue and silver",
    wrapper_style="modern minimalist",
    background="marble surface"
)
```

---

## Repository Structure

```
chocolate-diffussion/
├── README.md                              # This file
├── DATASET_PREPARATION_GUIDE.md           # Detailed dataset guidelines
├── prepare_dataset.py                     # Dataset validation script
├── chocolate_dreambooth_training.ipynb    # Training notebook
├── chocolate_inference.ipynb              # Inference notebook
├── training_data/                         # Your training images (you create)
├── chocolate-lora-model/                  # Trained model outputs (generated)
└── generated_chocolates/                  # Generated images (generated)
```

---

## Requirements

### Hardware

**Training:**
- GPU: NVIDIA T4 or better (16GB VRAM recommended)
- RAM: 16GB+
- Storage: ~10GB free space

**Inference:**
- GPU: NVIDIA GPU with 8GB+ VRAM (or CPU for slower generation)
- RAM: 8GB+
- Storage: ~8GB for model weights

### Software

- Python 3.10+
- CUDA 11.8+ (for GPU)
- Jupyter Notebook or Google Colab

### Python Dependencies

Install via pip:

```bash
pip install diffusers==0.25.0 transformers==4.36.0 accelerate==0.25.0 \
    peft==0.7.1 bitsandbytes==0.41.3 xformers==0.0.23.post1 \
    pillow safetensors wandb torch torchvision
```

Or use the notebooks - they include installation cells.

---

## Usage Guide

### Dataset Preparation

#### Image Requirements
- **Quantity**: 10-15 images
- **Resolution**: Minimum 512x512, ideally 1024x1024+
- **Format**: JPG, PNG, or WebP
- **Quality**: Sharp, well-lit, professional product photography

#### Content Guidelines
✅ **Good**:
- Consistent product style
- Various angles and contexts
- Clean backgrounds
- Professional lighting
- High resolution

❌ **Avoid**:
- Blurry or dark images
- Heavily filtered photos
- Cluttered backgrounds
- Watermarks or text overlays
- Mixed product categories

See the [Dataset Preparation Guide](DATASET_PREPARATION_GUIDE.md) for complete guidelines.

### Training

1. **Prepare your dataset** (see above)

2. **Open the training notebook**:
   ```bash
   jupyter notebook chocolate_dreambooth_training.ipynb
   ```

3. **Customize the instance prompt**:
   ```python
   instance_prompt: str = "a photo of chocobrand chocolate product"
   ```
   Replace `chocobrand` with your unique identifier.

4. **Run all cells** and wait ~15 minutes

5. **Download your trained LoRA weights** from `./chocolate-lora-model/`

#### Training Parameters (Optimized)

```python
resolution = 1024           # SDXL native resolution
max_train_steps = 500       # ~15 minutes on T4
learning_rate = 1e-4        # Good for product photography
rank = 4                    # Small LoRA = ~3MB file
```

Adjust if needed:
- **Faster training**: Reduce `max_train_steps` to 300-400
- **Higher quality**: Increase `max_train_steps` to 800-1000
- **Smaller file**: Reduce `rank` to 2-3
- **More flexibility**: Increase `rank` to 8-16

### Inference

1. **Open the inference notebook**:
   ```bash
   jupyter notebook chocolate_inference.ipynb
   ```

2. **Load your trained LoRA**:
   ```python
   LORA_MODEL_PATH = "./chocolate-lora-model"
   ```

3. **Generate images**:
   ```python
   prompt = "a photo of chocobrand chocolate bar with gold wrapper on marble"
   image = generate_image(prompt)
   ```

#### Prompt Engineering Tips

**Structure**: `a photo of [identifier] [product] [details], [context], [style]`

**Examples**:
```python
# Luxury brand
"a photo of chocobrand premium chocolate bar with burgundy and gold wrapper,
on silk fabric, luxury style, professional photography"

# Modern minimalist
"a photo of chocobrand chocolate bar with white minimalist wrapper,
on marble surface, clean modern style, studio lighting"

# Organic artisan
"a photo of chocobrand artisan bon bon with floral pattern,
on wooden board, natural rustic style, soft lighting"
```

**Key elements**:
- Use your unique identifier (e.g., "chocobrand")
- Specify product type (bar, bon bon, truffle)
- Describe wrapper/design (colors, style)
- Add context (background, props)
- Mention lighting and style

#### Generation Parameters

```python
num_inference_steps = 30   # 20-30 fast, 40-50 quality
guidance_scale = 7.5       # 7-9 balanced, higher = more prompt adherence
lora_scale = 1.0          # 0.6-1.0 (strength of your training)
seed = 42                 # For reproducible results
```

---

## Advanced Usage

### Fine-Tuning Training Parameters

If your results need adjustment:

**Problem**: Generated images don't match your style
- **Solution**: Increase `max_train_steps` to 800-1000
- Or increase `lora_scale` to 1.0 during inference

**Problem**: Overfitting (too similar to training images)
- **Solution**: Reduce `max_train_steps` to 300-400
- Or increase dataset size

**Problem**: Training too slow
- **Solution**: Reduce `resolution` to 768
- Or use a better GPU (A100, V100)

**Problem**: Out of memory errors
- **Solution**: Reduce `train_batch_size` to 1
- Enable `gradient_checkpointing` (already enabled)
- Reduce `resolution` to 768

### Batch Generation

Generate multiple variations efficiently:

```python
prompts = [
    "a photo of chocobrand chocolate bar with red wrapper...",
    "a photo of chocobrand chocolate bar with blue wrapper...",
    "a photo of chocobrand chocolate bar with green wrapper...",
]

images = batch_generate(prompts)
```

### Template-Based Generation

Use pre-defined style templates:

```python
luxury_img = use_template(
    "luxury",
    product="chocolate truffle",
    colors="burgundy and gold",
    background="silk fabric"
)
```

Available templates: `luxury`, `organic`, `modern`, `vintage`, `festive`

---

## Workflow Examples

### Example 1: Single Product, Multiple Brands

Train on your chocolate bar style, then generate with different brand colors:

```python
# Generate for different brands
brands = [
    ("Brand A", "red and gold", "elegant"),
    ("Brand B", "blue and silver", "modern"),
    ("Brand C", "green and brown", "organic"),
]

for name, colors, style in brands:
    image = generate_branded_product(
        product_type="chocolate bar",
        wrapper_colors=colors,
        wrapper_style=style,
        background="marble surface"
    )
    image.save(f"{name}_chocolate.png")
```

### Example 2: Product Line Expansion

Generate new product types based on your trained style:

```python
products = ["chocolate bar", "bon bon", "chocolate truffle", "chocolate square"]

for product in products:
    image = generate_branded_product(
        product_type=product,
        wrapper_colors="signature brand colors",
        wrapper_style="elegant premium",
        background="luxury setting"
    )
```

### Example 3: Marketing Assets

Generate variations for different marketing channels:

```python
# Hero image for website
hero = generate_image(
    "a photo of chocobrand chocolate bar, dramatic lighting,
    professional commercial photography"
)

# Social media square
social = generate_image(
    "a photo of chocobrand chocolate bar, lifestyle shot,
    bright natural lighting"
)

# Product detail shot
detail = generate_image(
    "a photo of chocobrand chocolate bar, close-up of wrapper texture,
    soft focus background"
)
```

---

## Troubleshooting

### Training Issues

**Training is very slow**
- Ensure you're using a GPU (check with `torch.cuda.is_available()`)
- Use Google Colab with T4 GPU
- Reduce `resolution` to 768

**Loss is not decreasing**
- Check your dataset quality
- Ensure images are diverse enough
- Try increasing `learning_rate` to 2e-4

**CUDA out of memory**
- Reduce `train_batch_size` to 1
- Reduce `resolution` to 768
- Close other applications using GPU

### Inference Issues

**Generated images don't match my style**
- Increase `lora_scale` to 1.0
- Use your instance identifier in prompts
- Try different seeds

**Images are blurry or low quality**
- Increase `num_inference_steps` to 40-50
- Increase `guidance_scale` to 8-9
- Check your training dataset quality

**Model not following prompts**
- Increase `guidance_scale` to 9-10
- Be more specific in prompts
- Use negative prompts effectively

**Generation is slow**
- Use a better GPU
- Reduce `num_inference_steps` to 20-25
- Enable `xformers` (should be auto-enabled)

---

## Best Practices

### Dataset
- Use consistent, high-quality images
- Include variety in angles and contexts
- Keep backgrounds clean and simple
- Aim for 12-15 images (sweet spot)

### Training
- Start with default parameters
- Monitor the loss - should decrease steadily
- Save checkpoints every 100 steps
- Don't overtrain (watch for overfitting)

### Generation
- Use specific, descriptive prompts
- Always include your instance identifier
- Experiment with different seeds
- Save metadata with images for reproducibility

### Production
- Generate multiple variations
- Use seed control for consistency
- Save high-resolution outputs (1024x1024)
- Test different guidance scales for best results

---

## License & Commercial Use

### Model License
- **SDXL Base**: [CreativeML Open RAIL++-M License](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md)
- **Commercial use**: ✅ Allowed
- **Your LoRA weights**: You own them!

### This Repository
- Code and notebooks: MIT License (see LICENSE)
- Use freely for commercial projects

---

## FAQ

**Q: How long does training take?**
A: ~15 minutes on a T4 GPU with 10-15 images and 500 training steps.

**Q: Can I train on CPU?**
A: Technically yes, but it will take hours. Use Google Colab's free GPU instead.

**Q: What if I only have 8 images?**
A: You can try, but results may be less robust. Aim for 10-15 for best results.

**Q: Can I use this for products other than chocolate?**
A: Absolutely! The pipeline works for any product photography. Just adjust prompts and dataset.

**Q: How do I share my trained model?**
A: Upload the LoRA weights to Hugging Face Hub or share the `chocolate-lora-model` folder directly.

**Q: Can I combine multiple LoRAs?**
A: Yes, diffusers supports loading multiple LoRAs simultaneously.

**Q: What's the difference between LoRA and full fine-tuning?**
A: LoRA only trains a small subset of parameters (~3MB), while full fine-tuning modifies the entire model (~7GB). LoRA is faster, uses less memory, and produces smaller files.

---

## Resources

### Official Documentation
- [Hugging Face Diffusers](https://huggingface.co/docs/diffusers)
- [SDXL Documentation](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
- [DreamBooth Paper](https://arxiv.org/abs/2208.12242)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)

### Tutorials
- [DreamBooth Training Guide](https://huggingface.co/docs/diffusers/training/dreambooth)
- [SDXL LoRA Tutorial](https://huggingface.co/docs/diffusers/training/lora)

### Community
- [Hugging Face Forums](https://discuss.huggingface.co/)
- [SDXL Community Models](https://huggingface.co/models?other=stable-diffusion-xl)

---

## Support

For issues, questions, or contributions:
- Open an issue on GitHub
- Check the troubleshooting section above
- Review the dataset preparation guide

---

## Citation

If you use this pipeline in your research or commercial projects, consider citing:

```bibtex
@software{chocolate_diffusion_pipeline,
  title={Chocolate Product Image Generation with SDXL DreamBooth LoRA},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/chocolate-diffussion}
}
```

---

**Happy chocolate generating! 🍫✨**
