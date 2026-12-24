"""
Section B — Task 1: Food Image Loader and Inspector
Program: Data Science | Assessment Code: M10-A1
Module 10 — Computer Vision (CV) Fundamentals + Projects

Sample image used: samples/sample_biryani.jpg
Output image saved: grayscale_food.jpg
"""

from pathlib import Path
import sys
import cv2


def main():
    # Define path to the sample food image (relative to this script's folder)
    base_dir = Path(__file__).resolve().parent
    image_path = base_dir / "samples" / "sample_biryani.jpg"
    output_path = base_dir / "grayscale_food.jpg"

    # Allow passing a custom image path from the command line if desired
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])

    # Load the food image using cv2.imread()
    image = cv2.imread(str(image_path))

    # Verify the image was read successfully
    if image is None:
        print(f"Error: Could not load image from '{image_path}'. "
              "Please verify the file path and ensure it is a valid image.")
        sys.exit(1)

    # Extract height, width, and colour channel count from .shape
    if len(image.shape) == 3:
        height, width, channels = image.shape
    else:
        height, width = image.shape
        channels = 1

    print("=== Section B - Task 1: Food Image Loader and Inspector ===")
    print(f"Loaded file   : {image_path.name}")
    print(f"Height        : {height} pixels")
    print(f"Width         : {width} pixels")
    print(f"Colour Channels: {channels}")

    # Convert the image to grayscale
    if channels == 3:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = image.copy()

    # Display original colour image and grayscale image in separate named windows
    cv2.imshow("Original Food Image (Colour)", image)
    cv2.imshow("Grayscale Food Image", gray_image)

    # Save the grayscale image to disk
    saved = cv2.imwrite(str(output_path), gray_image)
    if saved:
        print(f"Saved grayscale image successfully as: {output_path.name}")
    else:
        print(f"Error: Failed to save grayscale image to '{output_path}'.")

    print("Press any key inside an image window to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
