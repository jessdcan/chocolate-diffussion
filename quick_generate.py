#!/usr/bin/env python3
"""
Quick generation script for testing your trained LoRA model.
Usage: python quick_generate.py --prompt "your prompt here"
"""

import argparse
import torch
from diffusers import DiffusionPipeline
from pathlib import Path


def generate_image(
    prompt: str,
    lora_path: str = "./chocolate-lora-model",
    output_path: str = "./output.png",
    num_steps: int = 30,
    guidance_scale: float = 7.5,
    seed: int = None,
    lora_scale: float = 1.0,
):
    """
    Generate a single image using your trained LoRA model.

    Args:
        prompt: Text description of the image to generate
        lora_path: Path to your trained LoRA weights
        output_path: Where to save the generated image
        num_steps: Number of inference steps (20-50)
        guidance_scale: How closely to follow the prompt (7-9)
        seed: Random seed for reproducibility
        lora_scale: Strength of LoRA effect (0.6-1.0)
    """

    print("🍫 Chocolate Product Generator")
    print("=" * 60)

    # Check GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    if device == "cpu":
        print("⚠️  WARNING: Running on CPU will be very slow!")
        print("   Consider using a GPU for faster generation.\n")

    # Load base model
    print("\n📦 Loading SDXL base model...")
    print("   (This will download ~7GB on first run)")

    pipe = DiffusionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        variant="fp16" if device == "cuda" else None,
        use_safetensors=True,
    )

    # Load LoRA weights
    lora_path = Path(lora_path)
    if not lora_path.exists():
        print(f"\n❌ ERROR: LoRA model not found at {lora_path}")
        print("   Have you trained your model yet?")
        print("   Run the training notebook first!")
        return False

    print(f"\n🎨 Loading your trained LoRA from {lora_path}...")
    pipe.load_lora_weights(str(lora_path))

    # Move to device
    pipe = pipe.to(device)

    # Enable optimizations
    if device == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except:
            pass
        pipe.enable_vae_slicing()
        pipe.enable_vae_tiling()

    # Set seed
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
        print(f"🎲 Using seed: {seed}")

    # Generate
    print(f"\n✨ Generating image...")
    print(f"   Prompt: '{prompt}'")
    print(f"   Steps: {num_steps}")
    print(f"   Guidance: {guidance_scale}")
    print(f"   LoRA strength: {lora_scale}")
    print()

    with torch.inference_mode():
        image = pipe(
            prompt=prompt,
            negative_prompt=(
                "blurry, low quality, distorted, deformed, ugly, "
                "watermark, text, worst quality"
            ),
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            cross_attention_kwargs={"scale": lora_scale},
            height=1024,
            width=1024,
        ).images[0]

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)

    print(f"\n✅ Image saved to: {output_path}")
    print(f"   Resolution: 1024x1024")
    print()
    print("=" * 60)
    print("🎉 Generation complete!")

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Generate chocolate product images using your trained LoRA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic generation
  python quick_generate.py --prompt "a photo of chocobrand chocolate bar"

  # With custom styling
  python quick_generate.py \\
    --prompt "a photo of chocobrand chocolate bar with gold wrapper on marble" \\
    --output "./my_chocolate.png" \\
    --seed 42

  # High quality generation
  python quick_generate.py \\
    --prompt "a photo of chocobrand premium chocolate" \\
    --steps 50 \\
    --guidance 8.5

  # Adjust LoRA strength
  python quick_generate.py \\
    --prompt "a photo of chocobrand chocolate product" \\
    --lora-scale 0.8
        """
    )

    parser.add_argument(
        '--prompt', '-p',
        type=str,
        required=True,
        help='Text prompt describing the image to generate'
    )

    parser.add_argument(
        '--lora-path', '-l',
        type=str,
        default='./chocolate-lora-model',
        help='Path to trained LoRA weights (default: ./chocolate-lora-model)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default='./output.png',
        help='Output image path (default: ./output.png)'
    )

    parser.add_argument(
        '--steps', '-s',
        type=int,
        default=30,
        help='Number of inference steps (default: 30, range: 20-50)'
    )

    parser.add_argument(
        '--guidance', '-g',
        type=float,
        default=7.5,
        help='Guidance scale (default: 7.5, range: 7-9)'
    )

    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed for reproducibility (default: random)'
    )

    parser.add_argument(
        '--lora-scale',
        type=float,
        default=1.0,
        help='LoRA strength (default: 1.0, range: 0.6-1.0)'
    )

    args = parser.parse_args()

    # Generate
    success = generate_image(
        prompt=args.prompt,
        lora_path=args.lora_path,
        output_path=args.output,
        num_steps=args.steps,
        guidance_scale=args.guidance,
        seed=args.seed,
        lora_scale=args.lora_scale,
    )

    return 0 if success else 1


if __name__ == '__main__':
    exit(main())
