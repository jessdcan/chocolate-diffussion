#!/usr/bin/env python3
"""
Dataset Preparation Script for SDXL DreamBooth LoRA Training
Validates and prepares image datasets for chocolate product fine-tuning.
"""

import argparse
from pathlib import Path
from PIL import Image
import sys
from typing import List, Tuple
import shutil


class Colors:
    """Terminal colors for pretty output"""
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    END = '\033[0m'
    BOLD = '\033[1m'


def print_header(text: str):
    """Print formatted header"""
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{text:^60}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.END}\n")


def print_success(text: str):
    """Print success message"""
    print(f"{Colors.GREEN}✓ {text}{Colors.END}")


def print_warning(text: str):
    """Print warning message"""
    print(f"{Colors.YELLOW}⚠ {text}{Colors.END}")


def print_error(text: str):
    """Print error message"""
    print(f"{Colors.RED}✗ {text}{Colors.END}")


def print_info(text: str):
    """Print info message"""
    print(f"{Colors.BLUE}ℹ {text}{Colors.END}")


def get_image_files(directory: Path) -> List[Path]:
    """Get all image files from directory"""
    extensions = {'.jpg', '.jpeg', '.png', '.webp', '.JPG', '.JPEG', '.PNG', '.WEBP'}
    return [f for f in directory.iterdir() if f.suffix in extensions]


def validate_image_count(image_files: List[Path]) -> Tuple[bool, str]:
    """Validate the number of images"""
    count = len(image_files)

    if count < 10:
        return False, f"Only {count} images found. Minimum is 10. Add {10-count} more images."
    elif count > 20:
        return False, f"{count} images found. Maximum recommended is 20. Consider reducing by {count-20}."
    else:
        return True, f"{count} images found - optimal range!"


def validate_image_quality(image_path: Path, min_size: int = 512) -> Tuple[bool, str, dict]:
    """Validate individual image quality"""
    issues = []
    warnings = []
    info = {}

    try:
        with Image.open(image_path) as img:
            # Get image info
            width, height = img.size
            info['size'] = (width, height)
            info['mode'] = img.mode
            info['format'] = img.format

            # Check resolution
            if width < min_size or height < min_size:
                issues.append(f"Resolution too low: {width}x{height} (min {min_size}x{min_size})")

            # Check aspect ratio (warn if very different from square)
            aspect_ratio = width / height
            if aspect_ratio < 0.5 or aspect_ratio > 2.0:
                warnings.append(f"Unusual aspect ratio: {width}x{height} (will be center-cropped)")

            # Check color mode
            if img.mode not in ['RGB', 'RGBA']:
                warnings.append(f"Image mode is {img.mode}, will be converted to RGB")

            # Check file size (warn if very large or very small)
            file_size_mb = image_path.stat().st_size / (1024 * 1024)
            info['file_size_mb'] = file_size_mb

            if file_size_mb > 20:
                warnings.append(f"Large file size: {file_size_mb:.1f}MB (consider compressing)")
            elif file_size_mb < 0.1:
                warnings.append(f"Very small file: {file_size_mb:.2f}MB (may indicate low quality)")

    except Exception as e:
        issues.append(f"Cannot open image: {e}")
        return False, f"Error: {e}", info

    # Combine issues and warnings
    messages = []
    if issues:
        messages.extend(issues)
    if warnings:
        messages.extend(warnings)

    is_valid = len(issues) == 0
    message = "; ".join(messages) if messages else "OK"

    return is_valid, message, info


def resize_image(image_path: Path, output_path: Path, target_size: int = 1024):
    """Resize image to target size while maintaining aspect ratio"""
    with Image.open(image_path) as img:
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')

        # Calculate resize dimensions (maintain aspect ratio)
        width, height = img.size
        if width < height:
            new_width = target_size
            new_height = int(height * (target_size / width))
        else:
            new_height = target_size
            new_width = int(width * (target_size / height))

        # Resize
        img_resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

        # Center crop to square
        left = (new_width - target_size) // 2
        top = (new_height - target_size) // 2
        right = left + target_size
        bottom = top + target_size

        img_cropped = img_resized.crop((left, top, right, bottom))

        # Save
        img_cropped.save(output_path, 'PNG', quality=95)


def prepare_dataset(
    input_dir: Path,
    output_dir: Path,
    target_size: int = 1024,
    min_size: int = 512,
    dry_run: bool = False
):
    """Prepare dataset for training"""

    print_header("CHOCOLATE PRODUCT DATASET PREPARATION")

    # Check input directory
    if not input_dir.exists():
        print_error(f"Input directory does not exist: {input_dir}")
        return False

    # Get image files
    print_info(f"Scanning directory: {input_dir}")
    image_files = get_image_files(input_dir)

    if not image_files:
        print_error(f"No image files found in {input_dir}")
        print_info("Supported formats: JPG, JPEG, PNG, WebP")
        return False

    # Validate image count
    print_header("VALIDATING IMAGE COUNT")
    count_valid, count_msg = validate_image_count(image_files)
    if count_valid:
        print_success(count_msg)
    else:
        print_warning(count_msg)

    # Validate each image
    print_header("VALIDATING IMAGE QUALITY")
    valid_images = []
    invalid_images = []
    warnings_list = []

    for img_path in sorted(image_files):
        is_valid, message, info = validate_image_quality(img_path, min_size)

        if is_valid:
            valid_images.append(img_path)
            if message != "OK":
                print_warning(f"{img_path.name}: {message}")
                warnings_list.append((img_path, message))
            else:
                size = info.get('size', (0, 0))
                print_success(f"{img_path.name}: {size[0]}x{size[1]}")
        else:
            invalid_images.append(img_path)
            print_error(f"{img_path.name}: {message}")

    # Summary
    print_header("VALIDATION SUMMARY")
    print(f"Total images: {len(image_files)}")
    print(f"Valid images: {Colors.GREEN}{len(valid_images)}{Colors.END}")
    if invalid_images:
        print(f"Invalid images: {Colors.RED}{len(invalid_images)}{Colors.END}")
    if warnings_list:
        print(f"Warnings: {Colors.YELLOW}{len(warnings_list)}{Colors.END}")

    # Check if we have enough valid images
    if len(valid_images) < 10:
        print_error(f"\nInsufficient valid images! Need at least 10, have {len(valid_images)}")
        return False

    # Prepare dataset
    if not dry_run:
        print_header("PREPARING DATASET")

        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        print_info(f"Output directory: {output_dir}")

        # Process images
        for idx, img_path in enumerate(sorted(valid_images), 1):
            output_path = output_dir / f"image_{idx:03d}.png"

            try:
                # Check if resize is needed
                with Image.open(img_path) as img:
                    width, height = img.size
                    needs_resize = (width != target_size or height != target_size or
                                  img.mode != 'RGB')

                if needs_resize:
                    resize_image(img_path, output_path, target_size)
                    print_success(f"Processed {img_path.name} -> {output_path.name}")
                else:
                    shutil.copy2(img_path, output_path)
                    print_success(f"Copied {img_path.name} -> {output_path.name}")

            except Exception as e:
                print_error(f"Error processing {img_path.name}: {e}")

        print_header("PREPARATION COMPLETE")
        print_success(f"{len(valid_images)} images prepared in {output_dir}")
        print_info("Your dataset is ready for training!")

        # Print next steps
        print_header("NEXT STEPS")
        print("1. Review the prepared images in the output directory")
        print("2. Open 'chocolate_dreambooth_training.ipynb'")
        print("3. Update the DATASET_DIR to point to your prepared images")
        print("4. Customize the instance_prompt for your brand")
        print("5. Start training!")

    else:
        print_header("DRY RUN COMPLETE")
        print_info("No files were modified (dry run mode)")
        print_info(f"Run without --dry-run to prepare dataset in: {output_dir}")

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Prepare and validate image dataset for SDXL DreamBooth LoRA training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate dataset without making changes
  python prepare_dataset.py --input ./my_images --dry-run

  # Prepare dataset for training
  python prepare_dataset.py --input ./my_images --output ./training_data

  # Prepare with custom target size
  python prepare_dataset.py --input ./my_images --output ./training_data --size 768
        """
    )

    parser.add_argument(
        '--input', '-i',
        type=Path,
        required=True,
        help='Input directory containing raw images'
    )

    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=Path('./training_data'),
        help='Output directory for prepared dataset (default: ./training_data)'
    )

    parser.add_argument(
        '--size', '-s',
        type=int,
        default=1024,
        help='Target size for images (default: 1024)'
    )

    parser.add_argument(
        '--min-size', '-m',
        type=int,
        default=512,
        help='Minimum acceptable image size (default: 512)'
    )

    parser.add_argument(
        '--dry-run', '-d',
        action='store_true',
        help='Validate dataset without making changes'
    )

    args = parser.parse_args()

    # Prepare dataset
    success = prepare_dataset(
        input_dir=args.input,
        output_dir=args.output,
        target_size=args.size,
        min_size=args.min_size,
        dry_run=args.dry_run
    )

    # Exit with appropriate code
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
