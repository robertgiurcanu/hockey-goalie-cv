from pathlib import Path
import csv

import cv2
from ultralytics import YOLO


GOALIE_MODEL_PATH = "runs/detect/runs/goalie_v1-2/weights/best.pt"
STOCK_MODEL_PATH = "yolov8s.pt"

STOCK_CONF = 0.20    # must match the settings the answer keys were made with
GOALIE_CONF = 0.05   # kept low on purpose, since I always take the single most confident box
IOU_NEEDED = 0.5     # how much the predicted box has to overlap the real goalie box

TEST_SETS = [("tuning", Path("images/m2"), Path("results/answer_key.csv")), ("held_out", Path("images/m3_test"), Path("results/answer_key_test.csv")),]

OUTPUT_DIR = Path("outputs/m4_eval")



def load_answer_key(path):
    # Same format as Milestone 3...
    answers = {}

    with open(path) as file:
        reader = csv.DictReader(file)
        for row in reader:
            text = row["goalie_box"]
            numbers = []
            if text != "none":
                for part in text.split(";"):
                    numbers.append(int(part))
            answers[row["image"]] = numbers

    return answers


def iou(box_a, box_b):
    # Overlap area divided by the combined area of both boxes (0 = no overlap, 1 = identical)
    overlap_left = max(box_a[0], box_b[0])
    overlap_top = max(box_a[1], box_b[1])
    overlap_right = min(box_a[2], box_b[2])
    overlap_bottom = min(box_a[3], box_b[3])

    overlap_width = overlap_right - overlap_left
    overlap_height = overlap_bottom - overlap_top
    
    if overlap_width <= 0 or overlap_height <= 0:
        return 0.0

    overlap_area = overlap_width * overlap_height
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    return overlap_area / (area_a + area_b - overlap_area)


def get_key_boxes(stock_model, image_path, key_numbers):
    # The answer keys store box numbers from stock YOLO, so I re-run it with the same
    # settings to find where those boxes are. Numbering works like milestone2_batch.py.
    results = stock_model(str(image_path), conf=STOCK_CONF, verbose=False)
    result = results[0]

    key_boxes = []
    person_number = 0

    for box in result.boxes:
        cls_name = stock_model.names[int(box.cls[0])]
        if cls_name != "person":
            continue

        person_number = person_number + 1
        if person_number in key_numbers:
            key_boxes.append(box.xyxy[0].tolist())

    return key_boxes



stock_model = YOLO(STOCK_MODEL_PATH)
goalie_model = YOLO(GOALIE_MODEL_PATH)

overall_correct = 0
overall_total = 0

for set_name, image_folder, answer_key_path in TEST_SETS:
    answers = load_answer_key(answer_key_path)

    set_output_dir = OUTPUT_DIR / set_name
    set_output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = []
    for path in image_folder.iterdir():
        extension = path.suffix.lower()
        if extension == ".jpg" or extension == ".jpeg" or extension == ".png":
            image_paths.append(path)
    image_paths.sort()

    print(f"=== {set_name} ===")

    correct = 0
    total = 0

    for image_path in image_paths:
        key_numbers = []
        if image_path.name in answers:
            key_numbers = answers[image_path.name]

        key_boxes = get_key_boxes(stock_model, image_path, key_numbers)

        # The fine-tuned model's single most confident goalie box
        results = goalie_model(str(image_path), conf=GOALIE_CONF, verbose=False)
        result = results[0]

        best_box = None
        best_conf = 0.0
        for box in result.boxes:
            conf = float(box.conf[0])
            if conf > best_conf:
                best_conf = conf
                best_box = box.xyxy[0].tolist()

        # Correct if the predicted box overlaps one of the real goalie boxes enough
        best_iou = 0.0
        if best_box is not None:
            for key_box in key_boxes:
                overlap = iou(best_box, key_box)
                if overlap > best_iou:
                    best_iou = overlap

        total = total + 1
        if best_iou >= IOU_NEEDED:
            correct = correct + 1
            verdict = "CORRECT"
        else:
            verdict = "WRONG"

        if best_box is None:
            print(f"  {image_path.name}: no goalie detected -> {verdict}")
        else:
            print(f"  {image_path.name}: conf={best_conf:.2f}  iou={best_iou:.2f} -> {verdict}")


        # Yellow = real goalie from the answer key, green/red = the model's pick
        img = cv2.imread(str(image_path))
        thickness = max(2, int(img.shape[1] / 400))

        for key_box in key_boxes:
            cv2.rectangle(img, (int(key_box[0]), int(key_box[1])), (int(key_box[2]), int(key_box[3])), (0, 255, 255), thickness)

        if best_box is not None:
            if verdict == "CORRECT":
                color = (0, 255, 0)
            else:
                color = (0, 0, 255)

            cv2.rectangle(img, (int(best_box[0]), int(best_box[1])), (int(best_box[2]), int(best_box[3])), color, thickness * 2)
            cv2.putText(img, f"goalie {best_conf:.2f}", (int(best_box[0]), max(int(best_box[1]) - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, thickness * 0.4, color, thickness)

        cv2.imwrite(str(set_output_dir / image_path.name), img)

    print(f"  {set_name}: {correct}/{total} correct")
    print()
    overall_correct = overall_correct + correct
    overall_total = overall_total + total

print(f"Overall: {overall_correct}/{overall_total} correct")
print(f"Images saved to {OUTPUT_DIR}/")