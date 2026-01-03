#!/usr/bin/env python3
"""
Trim knife images to the cutting board boundary.
Detects the green border of the cutting board and crops to it.
"""

import cv2
import numpy as np
from pathlib import Path
import shutil


def find_cutting_board_bounds(image):
    """
    Detect the green border of the cutting board and return the bounding rectangle.
    """
    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Define range for the lime green color of the cutting board border
    # Lime green in HSV: Hue around 25-85, high saturation, medium-high value
    lower_green = np.array([25, 50, 50])
    upper_green = np.array([85, 255, 255])

    # Create mask for green areas
    mask = cv2.inRange(hsv, lower_green, upper_green)

    # Apply morphological operations to clean up the mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Find the largest contour (should be the cutting board border)
    largest_contour = max(contours, key=cv2.contourArea)

    # Get bounding rectangle
    x, y, w, h = cv2.boundingRect(largest_contour)

    # Add small padding to ensure we capture the full border
    padding = 5
    x = max(0, x - padding)
    y = max(0, y - padding)
    w = min(image.shape[1] - x, w + 2 * padding)
    h = min(image.shape[0] - y, h + 2 * padding)

    return (x, y, w, h)


def trim_image(input_path, output_path):
    """
    Trim a single image to the cutting board bounds.
    """
    # Read the image
    image = cv2.imread(str(input_path))

    if image is None:
        print(f"  Error: Could not read {input_path}")
        return False

    # Find the cutting board bounds
    bounds = find_cutting_board_bounds(image)

    if bounds is None:
        print(f"  Warning: Could not detect cutting board in {input_path.name}")
        # Copy original if detection fails
        shutil.copy2(input_path, output_path)
        return False

    x, y, w, h = bounds

    # Crop the image
    cropped = image[y:y+h, x:x+w]

    # Save the cropped image
    cv2.imwrite(str(output_path), cropped)

    return True


def main():
    # Define paths
    input_dir = Path("initial_images")
    output_dir = Path("trimmed_images")

    # Create output directory if it doesn't exist
    output_dir.mkdir(exist_ok=True)

    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
    image_files = [f for f in input_dir.iterdir() if f.suffix in image_extensions]

    if not image_files:
        print("No images found in initial_images/")
        return

    print(f"Found {len(image_files)} images to process")
    print("-" * 40)

    success_count = 0
    for image_file in sorted(image_files):
        output_path = output_dir / image_file.name

        print(f"Processing: {image_file.name}")

        if trim_image(image_file, output_path):
            print(f"  Saved to: {output_path}")
            success_count += 1
        else:
            print(f"  Copied original to: {output_path}")

    print("-" * 40)
    print(f"Successfully trimmed {success_count}/{len(image_files)} images")
    print(f"Output saved to: {output_dir}/")


if __name__ == "__main__":
    main()
