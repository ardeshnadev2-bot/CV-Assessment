"""
Section B — Task 2: Menu Photo Resizer and Colour Channel Analyser
Program: Data Science | Assessment Code: M10-A1
Module 10 — Computer Vision (CV) Fundamentals + Projects

Sample image used: samples/sample_biryani.jpg
"""

from pathlib import Path
import sys
import cv2
import numpy as np


def main():
    base_dir = Path(__file__).resolve().parent
    image_path = base_dir / "samples" / "sample_biryani.jpg"

    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])

    # Load the food image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: Could not load image from '{image_path}'. "
              "Please verify the file exists and is readable.")
        sys.exit(1)

    if len(image.shape) != 3 or image.shape[2] < 3:
        print("Error: Please provide a 3-channel colour (BGR) food image.")
        sys.exit(1)

    # Resize image to exactly 256x256 using cv2.INTER_AREA (best for downsampling)
    resized = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)

    # Split resized image into Blue, Green, and Red channels
    blue_ch, green_ch, red_ch = cv2.split(resized)

    # Calculate average pixel intensity of each channel (rounded to 2 decimals)
    avg_blue = round(float(np.mean(blue_ch)), 2)
    avg_green = round(float(np.mean(green_ch)), 2)
    avg_red = round(float(np.mean(red_ch)), 2)

    print("=== Section B - Task 2: Menu Photo Resizer & Colour Channel Analyser ===")
    print(f"Loaded file   : {image_path.name}")
    print(f"Original size : {image.shape[1]}x{image.shape[0]} (WxH)")
    print(f"Resized size  : {resized.shape[1]}x{resized.shape[0]} (WxH) [INTER_AREA]")
    print(f"Average Blue  (B) intensity: {avg_blue:.2f}")
    print(f"Average Green (G) intensity: {avg_green:.2f}")
    print(f"Average Red   (R) intensity: {avg_red:.2f}")

    # Identify dominant channel and provide a one-line summary
    channel_means = {
        "Red": (avg_red, "warm tones such as reds, oranges, saffron, browned meats, or spices"),
        "Green": (avg_green, "fresh, herbal, leafy, or vegetable-forward tones"),
        "Blue": (avg_blue, "cool tones, dark/bluish lighting, or cool-coloured plating/background"),
    }
    dominant_channel = max(channel_means, key=lambda ch: channel_means[ch][0])
    dom_value, dom_meaning = channel_means[dominant_channel]
    print(f"Summary: The {dominant_channel} channel has the highest average intensity "
          f"({dom_value:.2f}), suggesting the dish is dominated by {dom_meaning}.")

    # Display resized colour image and each individual channel as grayscale windows
    cv2.imshow("Resized Menu Photo (256x256)", resized)
    cv2.imshow("Blue Channel (Grayscale)", blue_ch)
    cv2.imshow("Green Channel (Grayscale)", green_ch)
    cv2.imshow("Red Channel (Grayscale)", red_ch)

    print("Press any key inside an image window to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
