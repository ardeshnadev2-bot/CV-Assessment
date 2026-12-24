# Section D — AI-Augmented Learning Submission Note

**Program:** Data Science | **Assessment Code:** M10-A1  
**Module 10:** Computer Vision (CV) Fundamentals + Projects

---

## 1. Exact Prompt Given to the AI Tool

> Write a Python program using OpenCV (`cv2`) that reads a food-item image from disk (`samples/sample_biryani.jpg`), resizes it to 300×300, converts it to grayscale, applies a 5×5 Gaussian blur, and runs Canny edge detection. Count and print the total number of edge pixels using `cv2.countNonZero()`. Display the original colour image and the final edge map side-by-side in one named window using `cv2.hconcat()`, save the edge map as `ai_edge_output.jpg`, and print a confirmation message containing both the total edge pixel count and the saved filename.

---

## 2. Submitted Code Files

- **Original AI-generated script:** [`ai_original.py`](./ai_original.py)
- **Corrected & debugged script:** [`ai_corrected.py`](./ai_corrected.py)

---

## 3. Summary of Changes (3–4 Lines)

In testing `ai_original.py`, it crashed immediately at `cv2.hconcat([img, edges])` because `img` kept its original dimensions and 3 BGR channels while `edges` was 300×300 with only 1 grayscale channel; it also lacked a file-not-found check after `cv2.imread()` and relied on hardcoded Canny thresholds `(100, 200)` that under-detect detail on dark or low-texture dishes like plain soup. In `ai_corrected.py`, I added `None`-image validation, used `INTER_AREA` downsampling to match both panels at 300×300, converted the edge map to 3-channel BGR with `cv2.cvtColor()` before `cv2.hconcat()`, and implemented adaptive median-based Canny thresholds so the pipeline handles both high-texture (`sample_biryani.jpg`) and low-texture (`sample_soup.jpg`) food images reliably without crashing.
