"""
Section D — Step 2: Corrected & Debugged Script (ai_corrected.py)
Program: Data Science | Assessment Code: M10-A1

Fixes applied over ai_original.py:
  1. Added file-not-found validation and clear error exit if cv2.imread() fails.
  2. Used cv2.INTER_AREA for clean downsampling to 300x300 and handled grayscale inputs safely.
  3. Replaced brittle hardcoded Canny thresholds (100, 200) with adaptive median-based
     thresholds so dark or low-texture images (e.g., soup) still produce sensible edges.
  4. Converted 1-channel edge map to 3-channel BGR and concatenated it with the
     300x300 resized colour image (matching size AND channel count) so cv2.hconcat() succeeds.

Default sample images tested:
  - High texture: samples/sample_biryani.jpg
  - Low texture : samples/sample_soup.jpg
"""

from pathlib import Path
import sys
import cv2
import numpy as np


def compute_adaptive_canny_thresholds(gray_blurred, sigma=0.33):
    """Compute adaptive low/high Canny thresholds based on median pixel intensity."""
    median_val = float(np.median(gray_blurred))
    low = int(max(10, (1.0 - sigma) * median_val))
    high = int(min(255, (1.0 + sigma) * median_val))
    # Guarantee a minimum gap on very dark or flat images
    if high <= low + 20:
        low = max(10, low // 2)
        high = min(255, max(low + 30, 80))
    return low, high


def main():
    base_dir = Path(__file__).resolve().parent
    image_path = base_dir / "samples" / "sample_biryani.jpg"
    output_path = base_dir / "ai_edge_output.jpg"

    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])

    # Fix 1: Validate image load before processing
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Error: Could not load image from '{image_path}'. "
              "Check the filename and path.")
        sys.exit(1)

    # Fix 2: Resize consistently with INTER_AREA so both hconcat inputs are 300x300
    resized = cv2.resize(img, (300, 300), interpolation=cv2.INTER_AREA)

    # Handle both colour (BGR) and already-grayscale inputs safely
    if len(resized.shape) == 3:
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        display_left = resized
    else:
        gray = resized.copy()
        display_left = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Fix 3: Adaptive Canny thresholds instead of hardcoded (100, 200)
    low_t, high_t = compute_adaptive_canny_thresholds(blurred)
    edges = cv2.Canny(blurred, low_t, high_t)

    # Count total edge pixels
    edge_count = cv2.countNonZero(edges)
    texture_label = "High texture" if edge_count > 5000 else "Low texture"

    print("=== Section D - Corrected Edge Detection Pipeline ===")
    print(f"Input image      : {image_path.name}")
    print(f"Canny thresholds : low={low_t}, high={high_t} (adaptive median)")
    print(f"Total edge pixels: {edge_count} ({texture_label})")

    # Fix 4: Convert 1-channel edge map to 3-channel BGR to match display_left for hconcat
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    combined = cv2.hconcat([display_left, edges_bgr])

    # Display side-by-side
    cv2.imshow("Original vs Edge Map (Corrected)", combined)

    # Save the edge map to disk and confirm count + filename
    saved = cv2.imwrite(str(output_path), edges)
    if saved:
        print(f"Saved '{output_path.name}' successfully with {edge_count} total edge pixels.")
    else:
        print(f"Error: Failed to save '{output_path}'.")

    print("Press any key inside the image window to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
