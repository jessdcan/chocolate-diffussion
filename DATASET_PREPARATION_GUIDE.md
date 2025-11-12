# Dataset Preparation Guide for Chocolate Product Fine-Tuning

This guide will help you prepare high-quality training data for your chocolate product image generation model.

---

## Quick Checklist

- [ ] 10-15 high-quality images
- [ ] Consistent product style across all images
- [ ] Resolution: minimum 512x512, ideally 1024x1024 or higher
- [ ] Clean, well-lit photographs
- [ ] Variety in angles and contexts
- [ ] Images show your branded chocolate products clearly

---

## Image Requirements

### Quantity
- **Minimum**: 10 images
- **Recommended**: 12-15 images
- **Maximum**: 20 images (more can lead to overfitting)

### Quality Standards

#### Resolution
- **Minimum**: 512x512 pixels
- **Recommended**: 1024x1024 pixels or higher
- **Note**: Images will be automatically resized to 1024x1024 during training

#### File Format
- **Accepted**: JPG, JPEG, PNG, WebP
- **Recommended**: PNG or high-quality JPG (90%+ quality)
- **Avoid**: Heavily compressed JPGs with artifacts

#### Image Quality
- ✅ **Sharp focus** on the chocolate product
- ✅ **Good lighting** - well-lit with minimal harsh shadows
- ✅ **Clean composition** - product is the clear focal point
- ✅ **High resolution** - no pixelation or blur
- ❌ **Avoid**: Blurry, dark, over-exposed, or heavily filtered images

---

## Content Guidelines

### Product Consistency

**What to include:**
- Same general product category (all bars, all bon bons, or mixed if intentional)
- Your branded chocolate products
- Products showing your specific wrapper/design style
- Consistent "look and feel" across images

**Example of good consistency:**
- All images show chocolate bars with artistic wrapper designs
- All images show premium, professionally photographed chocolates
- All images maintain a similar quality level

### Variety Within Consistency

While maintaining consistency, include variety in:

1. **Angles**
   - Top view
   - Side view
   - 45-degree angle
   - Close-ups
   - Full product shots

2. **Contexts**
   - On marble surfaces
   - On wooden tables
   - With packaging
   - Lifestyle settings
   - White/neutral backgrounds

3. **Lighting**
   - Natural light
   - Studio lighting
   - Soft diffused light
   - Directional light

4. **Arrangements**
   - Single product
   - Multiple products grouped
   - With complementary items (coffee, flowers, etc.)
   - In different orientations

### Background Recommendations

**Best backgrounds:**
- White or light neutral colors
- Natural materials (marble, wood)
- Fabric (silk, linen)
- Clean, uncluttered surfaces

**Avoid:**
- Busy patterns that distract from product
- Cluttered backgrounds
- Inconsistent colors that clash with brand

---

## Photography Tips

### Lighting
- Use natural window light or soft studio lighting
- Avoid harsh direct sunlight creating hard shadows
- Use diffusers to soften light
- Ensure even lighting across the product
- Side lighting can add dimension and texture

### Composition
- Keep the chocolate product as the clear subject
- Follow rule of thirds for dynamic composition
- Leave some negative space
- Ensure the product fills enough of the frame

### Camera Settings
- Use the highest quality setting on your camera
- Turn off any beauty filters or heavy processing
- Shoot in good lighting to avoid high ISO noise
- Use a tripod for sharp images if possible

---

## Common Mistakes to Avoid

### ❌ Too Much Variety
**Problem**: Images showing completely different types of products (bars, bon bons, truffles, cakes)
**Impact**: Model won't learn a consistent style
**Solution**: Focus on one product category or closely related categories

### ❌ Inconsistent Quality
**Problem**: Mix of professional photos and smartphone snapshots
**Impact**: Model learns to produce inconsistent quality
**Solution**: Use similar quality across all training images

### ❌ Over-Editing
**Problem**: Heavy Instagram filters, artistic effects, black & white
**Impact**: Model reproduces these effects in generations
**Solution**: Use natural, minimally edited photos

### ❌ Watermarks or Text
**Problem**: Training images with logos, watermarks, or text overlays
**Impact**: Model may generate unwanted text in outputs
**Solution**: Use clean images without text overlays

### ❌ Too Similar Images
**Problem**: All images from the same angle/lighting/setup
**Impact**: Model can't generalize to new contexts
**Solution**: Ensure variety in angles, lighting, and backgrounds

### ❌ Cluttered Backgrounds
**Problem**: Busy patterns, multiple objects, distracting elements
**Impact**: Model includes unwanted elements in generations
**Solution**: Use clean, simple backgrounds

---

## Dataset Organization

### File Structure
```
training_data/
├── image_001.jpg
├── image_002.jpg
├── image_003.jpg
├── ...
└── image_015.jpg
```

### File Naming
- Use simple, sequential names
- Avoid special characters
- Examples: `image_001.jpg`, `chocolate_01.png`, `product_1.jpg`

---

## Image Preparation Checklist

Before uploading your images, verify:

- [ ] **Count**: 10-15 images total
- [ ] **Resolution**: All images at least 1024x1024 (or will be resized)
- [ ] **Format**: JPG, PNG, or WebP
- [ ] **Quality**: Sharp, well-lit, professional looking
- [ ] **Consistency**: Same general product style/category
- [ ] **Variety**: Different angles, contexts, lighting
- [ ] **Backgrounds**: Clean and uncluttered
- [ ] **No text**: No watermarks or text overlays
- [ ] **No heavy editing**: Natural colors and minimal filters
- [ ] **Product focus**: Chocolate clearly visible in each image

---

## Example Dataset Composition

Here's an example of a well-balanced 12-image dataset for chocolate bars:

1. **Top view** - chocolate bar on marble, centered
2. **Angled view** - chocolate bar on wood, 45-degree angle
3. **Close-up** - wrapper detail, soft focus background
4. **With packaging** - bar partially unwrapped
5. **Lifestyle shot** - bar with coffee cup on table
6. **Studio shot** - bar on white background
7. **Different angle** - side view on silk fabric
8. **Multiple bars** - 2-3 bars arranged artistically
9. **Natural lighting** - bar near window with soft light
10. **Textured background** - bar on linen cloth
11. **Elevated view** - looking down at bar and scattered pieces
12. **Context shot** - bar in gift setting with ribbon

This provides variety while maintaining consistency around the chocolate bar concept.

---

## Using the Preparation Script

A Python script is provided to help validate and prepare your dataset:

```bash
python prepare_dataset.py --input ./my_images --output ./training_data
```

The script will:
- ✅ Validate image formats and quality
- ✅ Check resolution and resize if needed
- ✅ Verify you have the right number of images
- ✅ Generate a preview of your dataset
- ✅ Create warnings for potential issues

---

## After Preparation

Once your dataset is ready:

1. Open `chocolate_dreambooth_training.ipynb`
2. Upload images to the `training_data` folder
3. Run the dataset validation cell to preview
4. Adjust the `instance_prompt` to match your products
5. Start training!

---

## FAQ

**Q: Can I use images from different photographers?**
A: Yes, as long as they maintain consistent style and quality.

**Q: Should all images have the same background?**
A: No! Variety in backgrounds helps the model generalize better.

**Q: Can I include images of chocolate being eaten or broken?**
A: If that's part of your use case, yes. Otherwise, focus on pristine product shots.

**Q: What if I only have 8 images?**
A: You can try training, but results may be less robust. Consider taking 2-4 more photos.

**Q: Can I mix chocolate bars and bon bons?**
A: Only if both are core to your brand identity. Otherwise, pick one for better results.

**Q: Should I crop images tightly?**
A: Leave some space around the product. The model will center crop during training.

**Q: My images are different sizes. Is that okay?**
A: Yes, they'll be automatically resized to 1024x1024 during training.

---

## Need Help?

If you're unsure about your dataset:
1. Run the validation cells in the training notebook
2. Review the preview images
3. Check for warnings about image count or quality
4. Adjust your dataset based on feedback

**Remember**: Quality over quantity! 12 excellent images beat 20 mediocre ones.

---

**Good luck with your fine-tuning! 🍫**
