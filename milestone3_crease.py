from pathlib import Path
import cv2
import numpy as np

INPUT_DIR = Path("images/m2")
OUTPUT_DIR = Path("outputs/m3_crease")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# HSV range for the crease blue (we'll tune these)
CREASE_LOWER = np.array([90, 40, 100])    # H, S, V minimums
CREASE_UPPER = np.array([130, 255, 255])  # H, S, V maximums

# Collect all image files from the input folder
image_paths = []
for path in INPUT_DIR.iterdir():
    extension = path.suffix.lower()
    if extension == ".jpg":
        image_paths.append(path)

image_paths.sort()

for path in image_paths:
    img = cv2.imread(str(path))
    height = img.shape[0]
    width = img.shape[1]

    # Convert from BGR to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # White (255) where the pixel is in the crease color range, black (0) elsewhere
    mask = cv2.inRange(hsv, CREASE_LOWER, CREASE_UPPER)

    # Clean up the mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)    # remove small specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)   # fill small holes

    # How much of the image is "crease"
    crease_pixels = cv2.countNonZero(mask)
    total_pixels = width * height
    crease_percent = crease_pixels / total_pixels * 100
    print(f"{path.name}: {crease_percent:.1f}% crease pixels")

    # Overlay: tint crease pixels magenta on the original image
    overlay = img.copy()
    overlay[mask > 0] = (255, 0, 255)
    blended = cv2.addWeighted(img, 0.6, overlay, 0.4, 0)

    # Put the overlay and the raw mask side by side
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    combined = np.hstack((blended, mask_bgr))

    output_path = OUTPUT_DIR / path.name
    cv2.imwrite(str(output_path), combined)

print(f"\nSaved to {OUTPUT_DIR}/")