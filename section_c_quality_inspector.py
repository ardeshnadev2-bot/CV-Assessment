"""
Section C — Mini Capstone Project: Food Delivery Image Quality Inspector
Program: Data Science | Assessment Code: M10-A1
Module 10 — Computer Vision (CV) Fundamentals + Projects

Default sample image: samples/sample_biryani.jpg
Outputs:
  Option 1: <original_name>_gray.jpg
"""

from pathlib import Path
import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE = BASE_DIR / "samples" / "sample_biryani.jpg"


def rotate_image(image, angle_deg):
    """Rotate image counter-clockwise by angle_deg with expanded bounds (no clipping)."""
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    cos_val = abs(matrix[0, 0])
    sin_val = abs(matrix[0, 1])
    new_w = int(round((height * sin_val) + (width * cos_val)))
    new_h = int(round((height * cos_val) + (width * sin_val)))

    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]

    return cv2.warpAffine(image, matrix, (new_w, new_h))


def ensure_image_loaded(image):
    """Check if an image is currently loaded in session state."""
    if image is None:
        print("\n[Notice] No image loaded yet. Please run Option 1 first.")
        return False
    return True


def option_load_and_inspect():
    """Option 1: Load image, inspect dimensions, display colour & gray, save gray copy."""
    raw_path = input(
        f"\nEnter image path (press Enter for default '{DEFAULT_IMAGE.name}'): "
    ).strip()

    if not raw_path:
        image_path = DEFAULT_IMAGE
    else:
        candidate = Path(raw_path)
        image_path = candidate if candidate.is_absolute() else (BASE_DIR / candidate)

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: Could not load image from '{image_path}'. Check path and file format.")
        return None, None

    if len(image.shape) == 3:
        height, width, channels = image.shape
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        height, width = image.shape
        channels = 1
        gray = image.copy()

    print("\n--- Option 1: Image Inspection Report ---")
    print(f"Filename        : {image_path.name}")
    print(f"Height          : {height} px")
    print(f"Width           : {width} px")
    print(f"Colour Channels : {channels}")

    gray_filename = f"{image_path.stem}_gray.jpg"
    gray_output_path = BASE_DIR / gray_filename
    if cv2.imwrite(str(gray_output_path), gray):
        print(f"Saved grayscale copy as: {gray_filename}")
    else:
        print(f"Error: Failed to save grayscale copy '{gray_output_path}'.")

    cv2.imshow("Option 1 - Original Image", image)
    cv2.imshow("Option 1 - Grayscale Image", gray)
    print("Press any key in an image window to return to menu...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return image, image_path


def option_resize_and_analyse(image):
    """Option 2: Resize to 256x256 (INTER_AREA), split B/G/R, print means & display."""
    if not ensure_image_loaded(image):
        return

    if len(image.shape) != 3 or image.shape[2] < 3:
        print("Error: Loaded image is grayscale. Please load a 3-channel colour image.")
        return

    resized = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    b_ch, g_ch, r_ch = cv2.split(resized)

    avg_b = round(float(np.mean(b_ch)), 2)
    avg_g = round(float(np.mean(g_ch)), 2)
    avg_r = round(float(np.mean(r_ch)), 2)

    print("\n--- Option 2: Colour Channel Analysis (256x256 INTER_AREA) ---")
    print(f"Average Blue  (B): {avg_b:.2f}")
    print(f"Average Green (G): {avg_g:.2f}")
    print(f"Average Red   (R): {avg_r:.2f}")

    means = {"Blue": avg_b, "Green": avg_g, "Red": avg_r}
    dominant = max(means, key=means.get)
    print(f"Dominant Channel : {dominant} ({means[dominant]:.2f})")

    cv2.imshow("Option 2 - Blue Channel", b_ch)
    cv2.imshow("Option 2 - Green Channel", g_ch)
    cv2.imshow("Option 2 - Red Channel", r_ch)
    print("Press any key in an image window to return to menu...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def option_transform_pipeline(image):
    """Option 3: Rotate by user angle, crop central 60%, flip horizontally."""
    if not ensure_image_loaded(image):
        return

    angle_str = input("\nEnter rotation angle in degrees (e.g. 45 or -90): ").strip()
    try:
        angle = float(angle_str)
    except ValueError:
        print("Error: Invalid angle. Please enter a numeric value.")
        return

    # 1. Rotate
    rotated = rotate_image(image, angle)

    # 2. Crop central 60% (discard 20% border on each side)
    rot_h, rot_w = rotated.shape[:2]
    y1, y2 = int(round(rot_h * 0.2)), int(round(rot_h * 0.8))
    x1, x2 = int(round(rot_w * 0.2)), int(round(rot_w * 0.8))
    cropped = rotated[y1:y2, x1:x2]

    # 3. Flip horizontally
    flipped = cv2.flip(cropped, 1)

    print("\n--- Option 3: Transformation Pipeline ---")
    print(f"Rotated ({angle}°) size : {rot_w}x{rot_h}")
    print(f"Central 60% crop size   : {cropped.shape[1]}x{cropped.shape[0]}")
    print(f"Flipped horizontally    : {flipped.shape[1]}x{flipped.shape[0]}")

    cv2.imshow(f"Option 3 - Step 1: Rotated ({angle} deg)", rotated)
    cv2.imshow("Option 3 - Step 2: Central 60% Crop", cropped)
    cv2.imshow("Option 3 - Step 3: Flipped Horizontally", flipped)
    print("Press any key in an image window to return to menu...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def option_edge_quality_scan(image):
    """Option 4: Gaussian blur (5x5), Canny edge detection, countNonZero verdict."""
    if not ensure_image_loaded(image):
        return

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    edge_pixels = cv2.countNonZero(edges)
    verdict = (
        "High texture (good detail)"
        if edge_pixels > 5000
        else "Low texture (may need re-shoot)"
    )

    print("\n--- Option 4: Edge-Based Quality Scan ---")
    print(f"Total edge pixels : {edge_pixels}")
    print(f"Quality verdict   : {verdict}")

    cv2.imshow("Option 4 - Canny Edge Map", edges)
    print("Press any key in an image window to return to menu...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def print_menu(current_path):
    status = current_path.name if current_path is not None else "None loaded"
    print("\n====================================================")
    print("  Food Delivery Image Quality Inspector (M10-A1 C)  ")
    print(f"  Current Image: {status}")
    print("====================================================")
    print("  1. Load & inspect image")
    print("  2. Resize and analyse colour channels")
    print("  3. Apply transformation pipeline (rotate/crop/flip)")
    print("  4. Run edge-based quality scan")
    print("  5. Exit")
    print("----------------------------------------------------")


def main():
    current_image = None
    current_path = None

    while True:
        print_menu(current_path)
        choice = input("Select an option (1-5): ").strip()

        if choice == "1":
            img, path = option_load_and_inspect()
            if img is not None:
                current_image, current_path = img, path
        elif choice == "2":
            option_resize_and_analyse(current_image)
        elif choice == "3":
            option_transform_pipeline(current_image)
        elif choice == "4":
            option_edge_quality_scan(current_image)
        elif choice == "5":
            print("\nExiting Food Delivery Image Quality Inspector. Goodbye!")
            cv2.destroyAllWindows()
            break
        else:
            print("\nInvalid selection. Please enter a number from 1 to 5.")


if __name__ == "__main__":
    main()
