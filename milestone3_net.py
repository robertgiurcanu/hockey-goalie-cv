from pathlib import Path
import math
import cv2
import numpy as np

INPUT_DIR = Path("images/m2")
OUTPUT_DIR = Path("outputs/m3_net")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Red wraps around the hue scale (near 0 AND near 179), so we need two ranges
RED_LOWER_1 = np.array([0, 120, 70])
RED_UPPER_1 = np.array([10, 255, 255])
RED_LOWER_2 = np.array([170, 120, 70])
RED_UPPER_2 = np.array([179, 255, 255])

# Line rules
MIN_LENGTH_FRACTION = 0.10   # a post must be at least 10% of the image height long
MAX_GAP_FRACTION = 0.02      # allow gaps (e.g. a pad covering the post) up to 2% of the height
MAX_ANGLE_FROM_VERTICAL = 20 # degrees; posts are close to vertical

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

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Red mask (both hue ranges combined)
    mask_1 = cv2.inRange(hsv, RED_LOWER_1, RED_UPPER_1)
    mask_2 = cv2.inRange(hsv, RED_LOWER_2, RED_UPPER_2)
    mask = cv2.bitwise_or(mask_1, mask_2)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Keep only the OUTLINES of the red regions, so solid areas don't produce lines
    edges = cv2.Canny(mask, 50, 150)

    min_length = int(MIN_LENGTH_FRACTION * height)
    max_gap = int(MAX_GAP_FRACTION * height)

    # Find straight line segments in the red mask
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=60, minLineLength=min_length, maxLineGap=max_gap)
    result_img = img.copy()
    post_count = 0

    print(f"{path.name} ({width}x{height})  min_length={min_length}")

    if lines is not None:
        for line in lines:
            coords = line.flatten()  
            x1 = int(coords[0])
            y1 = int(coords[1])
            x2 = int(coords[2])
            y2 = int(coords[3])

            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            length = math.sqrt(dx * dx + dy * dy)

            # 0 degrees = perfectly vertical, 90 = perfectly horizontal
            angle_from_vertical = math.degrees(math.atan2(dx, dy))

            if angle_from_vertical <= MAX_ANGLE_FROM_VERTICAL:
                post_count = post_count + 1
                cv2.line(result_img, (x1, y1), (x2, y2), (0, 255, 0), 4)     # green = post
                print(f"  POST      length={length:.0f}  angle={angle_from_vertical:.0f}  x={x1}->{x2}")
            else:
                cv2.line(result_img, (x1, y1), (x2, y2), (255, 0, 0), 2)     # blue = not vertical
                print(f"  skipped   length={length:.0f}  angle={angle_from_vertical:.0f}")

    if post_count == 0:
        print("  (no posts found)")
    print()

    # Results on the left, raw red mask on the right
    mask_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    combined = np.hstack((result_img, mask_bgr))

    output_path = OUTPUT_DIR / path.name
    cv2.imwrite(str(output_path), combined)

print(f"Saved to {OUTPUT_DIR}/")