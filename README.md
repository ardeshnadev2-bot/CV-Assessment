# Data Science — Module 10 Assessment (M10-A1)
## Computer Vision (CV) Fundamentals + Projects

This folder contains complete solutions for **Sections A, B, C, and D**, along with sample input images, generated output images, and visual output preview montages.

---

## Deliverable Map

### Section A — Concept Application
- [`Section_A_Concept_Application.md`](./Section_A_Concept_Application.md) — Written answers for scenarios **S1–S6**.

### Section B — Practical Coding Tasks
- **Task 1:** [`task1_food_image_loader.py`](./task1_food_image_loader.py) — Loads `samples/sample_biryani.jpg`, prints shape/channels, displays colour & grayscale windows, saves `grayscale_food.jpg`.
- **Task 2:** [`task2_menu_photo_resizer.py`](./task2_menu_photo_resizer.py) — Resizes `samples/sample_biryani.jpg` to `256×256` (`INTER_AREA`), splits B/G/R channels, prints means & dominant channel summary, displays all 4 windows.
- **Task 3:** [`task3_packaging_label_scanner.py`](./task3_packaging_label_scanner.py) — Rotates `samples/sample_packaging_label.jpg` 90° CW, crops lower-right quadrant, flips horizontally, applies `GaussianBlur(5×5, 0)` + `Canny(50, 150)`, displays all windows, saves `label_edges.jpg`.
- **Task 4:** [`task4_live_face_verifier.py`](./task4_live_face_verifier.py) — Live webcam Haar cascade face verifier (`minNeighbors=6`, `minSize=(80, 80)`), draws green rectangle + `'Agent Detected'`, saves `agent_snapshot.jpg` on `'s'`, exits cleanly on `'q'`.

### Section C — Mini Capstone Project
- [`section_c_quality_inspector.py`](./section_c_quality_inspector.py) — Menu-driven Food Delivery Image Quality Inspector (Options 1–5): load/inspect + `<original_name>_gray.jpg`, resize & channel analysis, rotate/central-60%-crop/flip pipeline, and Gaussian + Canny edge quality verdict (`> 5000` edge pixels).

### Section D — AI-Augmented Learning
- [`ai_original.py`](./ai_original.py) — Original AI-generated script (preserves missing validation, hardcoded Canny thresholds, and `cv2.hconcat` size/channel mismatch crash).
- [`ai_corrected.py`](./ai_corrected.py) — Debugged & fixed version with file validation, `INTER_AREA` resize matching, grayscale-to-BGR conversion before `cv2.hconcat()`, and adaptive median-based Canny thresholds. Saves `ai_edge_output.jpg`.
- [`Section_D_Submission_Note.md`](./Section_D_Submission_Note.md) — Exact AI prompt used + 3–4 line summary of fixes.

### Samples & Generated Previews
- `samples/sample_biryani.jpg` — High-texture food photo (1024×1024)
- `samples/sample_soup.jpg` — Low-texture plain soup photo (1024×1024)
- `samples/sample_packaging_label.jpg` — Cloud kitchen delivery bag with nutrition label (800×800)
- `outputs/` — Output montage PNG screenshots combining displayed windows and console output for Tasks 1–3, Section C, and Section D.

---

## How to Run

```powershell
python task1_food_image_loader.py
python task2_menu_photo_resizer.py
python task3_packaging_label_scanner.py
python task4_live_face_verifier.py
python section_c_quality_inspector.py
python ai_corrected.py samples/sample_biryani.jpg
python ai_corrected.py samples/sample_soup.jpg
```

> **Note for Task 4 (OpenCV 5.x environment):**  
> This machine currently has both `opencv-python 5.0.0.93` and `opencv-python-headless 4.13.0.92` installed. Because OpenCV 5.0.0 removed `cv2.CascadeClassifier`, install OpenCV 4.x before running Task 4 on your webcam:
> ```powershell
> pip uninstall -y opencv-python opencv-python-headless
> pip install "opencv-python<5"
> ```
