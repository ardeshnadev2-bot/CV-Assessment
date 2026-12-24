"""
Section B — Task 3: Packaging Label Transformer and Edge Scanner
Program: Data Science | Assessment Code: M10-A1
Module 10 — Computer Vision (CV) Fundamentals + Projects

Sample image used: samples/sample_packaging_label.jpg
Output image saved: label_edges.jpg
"""

from pathlib import Path
import sys
import cv2
import numpy as np


def rotate_image_clockwise(image, angle_deg):
    """Rotate an image clockwise by angle_deg using getRotationMatrix2D and warpAffine."""
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)

    # OpenCV uses positive angles for counter-clockwise, so negative = clockwise
    matrix = cv2.getRotationMatrix2D(center, -angle_deg, 1.0)

    # Compute expanded bounding dimensions so no corners are clipped on non-square images
    cos_val = abs(matrix[0, 0])
    sin_val = abs(matrix[0, 1])
    new_width = int(round((height * sin_val) + (width * cos_val)))
    new_height = int(round((height * cos_val) + (width * sin_val)))

    # Adjust translation to keep the rotated image centered
    matrix[0, 2] += (new_width / 2.0) - center[0]
    matrix[1, 2] += (new_height / 2.0) - center[1]

    return cv2.warpAffine(image, matrix, (new_width, new_height))


def main():
    base_dir = Path(__file__).resolve().parent
    image_path = base_dir / "samples" / "sample_packaging_label.jpg"
    output_path = base_dir / "label_edges.jpg"

    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])

    # Load food packaging image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: Could not load packaging image from '{image_path}'. "
              "Please verify the file path.")
        sys.exit(1)

    print("=== Section B - Task 3: Packaging Label Transformer & Edge Scanner ===")
    print(f"Loaded file: {image_path.name} ({image.shape[1]}x{image.shape[0]})")

    # Step 1: Rotate 90 degrees clockwise
    rotated = rotate_image_clockwise(image, 90)
    print(f"Step 1 - Rotated 90° clockwise: {rotated.shape[1]}x{rotated.shape[0]}")

    # Step 2: Crop the lower-right quadrant using NumPy slicing
    rot_h, rot_w = rotated.shape[:2]
    cropped = rotated[rot_h // 2 :, rot_w // 2 :]
    print(f"Step 2 - Cropped lower-right quadrant: {cropped.shape[1]}x{cropped.shape[0]}")

    # Step 3: Flip the cropped region horizontally
    flipped = cv2.flip(cropped, 1)
    print(f"Step 3 - Flipped horizontally: {flipped.shape[1]}x{flipped.shape[0]}")

    # Step 4: Apply Gaussian blur (kernel 5x5, sigmaX=0) to suppress noise
    blurred = cv2.GaussianBlur(flipped, (5, 5), 0)

    # Step 5: Run Canny edge detection (thresholds: low=50, high=150)
    low_threshold, high_threshold = 50, 150
    edges = cv2.Canny(blurred, low_threshold, high_threshold)
    edge_count = cv2.countNonZero(edges)
    print(f"Step 4 - GaussianBlur (5x5, sigmaX=0) + Canny({low_threshold}, {high_threshold})")
    print(f"Detected edge pixels: {edge_count}")

    # Display the three transformation steps and the final edge map
    cv2.imshow("Step 1 - Rotated 90 deg CW", rotated)
    cv2.imshow("Step 2 - Cropped Lower-Right Quadrant", cropped)
    cv2.imshow("Step 3 - Flipped Horizontally", flipped)
    cv2.imshow("Label Edges", edges)

    # Save the edge map as label_edges.jpg
    saved = cv2.imwrite(str(output_path), edges)
    if saved:
        print(f"Saved edge map successfully as: {output_path.name}")
    else:
        print(f"Error: Failed to save edge map to '{output_path}'.")

    print("Press any key inside an image window to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
