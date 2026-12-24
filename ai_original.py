"""
Section D — Step 1: AI-Generated Original Script (ai_original.py)
Program: Data Science | Assessment Code: M10-A1

NOTE: This intentionally preserves the original AI-generated bugs/limitations
for comparison with ai_corrected.py as required in Section D.
Sample image referenced: samples/sample_biryani.jpg
"""

import cv2

# Load food image (BUG 1: no file-not-found / None validation)
img = cv2.imread("samples/sample_biryani.jpg")

# Resize to 300x300, convert to grayscale, blur, and run Canny
resized = cv2.resize(img, (300, 300))
gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# BUG 2: Hardcoded high thresholds miss edges on dark/low-contrast images
edges = cv2.Canny(blurred, 100, 200)

# Count edge pixels
edge_count = cv2.countNonZero(edges)
print(f"Total edge pixels: {edge_count}")

# BUG 3: Fails with OpenCV error because 'img' is original size (not 300x300)
# and 'edges' is 1-channel grayscale while 'img' is 3-channel BGR
combined = cv2.hconcat([img, edges])

# Display side-by-side
cv2.imshow("Original vs Edge Map", combined)

# Save edge map
cv2.imwrite("ai_edge_output.jpg", edges)
print(f"Saved ai_edge_output.jpg with {edge_count} edge pixels.")

cv2.waitKey(0)
cv2.destroyAllWindows()
