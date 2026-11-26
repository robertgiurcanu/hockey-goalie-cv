from pathlib import Path
from ultralytics import YOLO
import cv2

MODEL_NAME = "yolov8m.pt"   # step 4: change to yolov8s.pt / yolov8m.pt
CONF_MIN = 0.10             # keep weak detections so we can see the goalie

INPUT_DIR = Path("images/m2")
OUTPUT_DIR = Path("outputs") / Path(MODEL_NAME).stem   # outputs/yolov8n/
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_NAME)

# Collect all image files from the input folder
image_paths = []
for path in INPUT_DIR.iterdir():
    extension = path.suffix.lower()
    if extension == ".jpg" or extension == ".jpeg" or extension == ".png":
        image_paths.append(path)

image_paths.sort()

print(f"Model: {MODEL_NAME} | {len(image_paths)} images")
print()

# Run detection on each image
for path in image_paths:
    results = model(str(path), conf=CONF_MIN, verbose=False)
    result = results[0]

    img = cv2.imread(str(path))
    
    clean_img = img.copy()   # untouched copy for the one-box images

    single_dir = OUTPUT_DIR / path.stem     # e.g. outputs/yolov8n/crowded1/
    single_dir.mkdir(parents=True, exist_ok=True)

    height = result.orig_shape[0]
    width = result.orig_shape[1]

    # Scale font size to the image size
    scale = width / 1000
    if scale < 0.7:
        scale = 0.7

    font_size = 0.6 * scale

    inference_ms = result.speed["inference"]
    print(f"{path.name} ({width}x{height}), {inference_ms:.0f}ms")

    person_number = 0

    for box in result.boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]

        if cls_name != "person":
            continue

        person_number = person_number + 1

        conf = float(box.conf[0])

        coords = box.xyxy[0].tolist()
        x_min = int(coords[0])
        y_min = int(coords[1])
        x_max = int(coords[2])
        y_max = int(coords[3])

        print(f"  #{person_number}  conf={conf:.2f}  box=({x_min},{y_min},{x_max},{y_max})")

         # Save an image with ONLY this box drawn on it
        single_img = clean_img.copy()
        cv2.rectangle(single_img, (x_min, y_min), (x_max, y_max), (0, 0, 255), 4)

        single_label = f"#{person_number} {conf:.2f}"
        cv2.putText(single_img, single_label, (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

        single_name = f"{person_number:02d}_conf{conf:.2f}.jpg"
        single_path = single_dir / single_name
        cv2.imwrite(str(single_path), single_img)

        # Pick a color based on confidence (OpenCV uses BGR)
        if conf >= 0.5:
            color = (0, 255, 0)      # green: confident
            thickness = int(3 * scale)
        elif conf >= 0.25:
            color = (0, 255, 255)    # yellow: YOLO would keep these by default
            thickness = int(2 * scale)
        else:
            color = (0, 0, 255)      # red: only shown because CONF_MIN = 0.10
            thickness = 1

        if thickness < 1:
            thickness = 1

        pt1 = (x_min, y_min)
        pt2 = (x_max, y_max)
        cv2.rectangle(img, pt1, pt2, color, thickness)

        # Make sure to skip if confidence is too low
        if conf < 0.25:
            continue

        # Measure the label so we can draw a filled background behind it
        label = f"#{person_number} {conf:.2f}"
        text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_size, 1)
        text_w = text_size[0]
        text_h = text_size[1]

        # Put the label above the box; if there's no room, put it just inside the top
        text_x = x_min
        text_y = y_min - 5
        if text_y - text_h < 0:
            text_y = y_min + text_h + 5

        background_top_left = (text_x, text_y - text_h - 4)
        background_bottom_right = (text_x + text_w + 4, text_y + baseline)
        cv2.rectangle(img, background_top_left, background_bottom_right, color, -1)   # -1 = filled

        cv2.putText(img, label, (text_x + 2, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_size, (0, 0, 0), 1)

    if person_number == 0:
        print("  (no persons detected)")

    output_path = OUTPUT_DIR / path.name
    cv2.imwrite(str(output_path), img)
    print()

print(f"Annotated images saved to {OUTPUT_DIR}/")