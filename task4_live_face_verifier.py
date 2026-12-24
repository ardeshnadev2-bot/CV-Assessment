"""
Section B — Task 4: Live Delivery Agent Face Verifier
Program: Data Science | Assessment Code: M10-A1
Module 10 — Computer Vision (CV) Fundamentals + Projects

Source: Default webcam via cv2.VideoCapture(0)
Snapshot saved on 's' key: agent_snapshot.jpg
Quit on 'q' key
"""

from pathlib import Path
import sys
import cv2


def main():
    base_dir = Path(__file__).resolve().parent
    snapshot_path = base_dir / "agent_snapshot.jpg"

    # Load Haar cascade classifier for frontal face detection
    if not hasattr(cv2, "CascadeClassifier"):
        print(
            f"Error: cv2.CascadeClassifier is not available in OpenCV {cv2.__version__}.\n"
            "OpenCV 5.x removed/relocated the legacy Haar Cascade API.\n"
            "To run this script with Haar Cascade face detection, install OpenCV 4.x:\n"
            '  pip uninstall -y opencv-python opencv-python-headless\n'
            '  pip install "opencv-python<5"'
        )
        sys.exit(1)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print(f"Error: Failed to load Haar cascade from '{cascade_path}'.")
        sys.exit(1)

    # Open the default webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open default webcam (index 0). "
              "Please ensure a camera is connected and not used by another app.")
        sys.exit(1)

    print("=== Section B - Task 4: Live Delivery Agent Face Verifier ===")
    print("Webcam opened successfully.")
    print("Controls: Press 's' to save snapshot (agent_snapshot.jpg) | Press 'q' to quit.")

    window_name = "Delivery Agent Verifier"

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to read frame from webcam. Exiting...")
                break

            # Convert frame to grayscale for Haar cascade detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect frontal faces with tuned parameters to reduce false positives
            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(80, 80),
            )

            # Draw green bounding box and 'Agent Detected' label for each face
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                text_y = y - 10 if y - 10 > 20 else y + 25
                cv2.putText(
                    frame,
                    "Agent Detected",
                    (x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            # Show live video stream
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                saved = cv2.imwrite(str(snapshot_path), frame)
                if saved:
                    print(f"Snapshot saved successfully as: {snapshot_path.name} "
                          f"({len(faces)} face(s) detected)")
                else:
                    print(f"Error: Could not save snapshot to '{snapshot_path}'.")
            elif key == ord("q"):
                print("Quit requested by user. Closing verifier...")
                break
    finally:
        # Release webcam resource and close all OpenCV windows cleanly
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
