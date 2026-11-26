from ultralytics import YOLO
import cv2

# Load a pre-trained YOLOv8 model (small variant, good balance of speed/accuracy)
model = YOLO("yolov8n.pt")

results = model("images/firstTest.jpg")

result = results[0]  # our single image's results

for box in result.boxes:
    xyxy = box.xyxy[0]        # tensor: [x_min, y_min, x_max, y_max]
    conf = box.conf[0]        # confidence score
    cls_id = int(box.cls[0])  # class ID (integer)
    cls_name = model.names[cls_id]  # human-readable class name

    print(f"Class: {cls_name}, Confidence: {conf:.2f}, Box: {xyxy.tolist()}")

img = cv2.imread("images/firstTest.jpg")  # BGR

for box in result.boxes:
    cls_id = int(box.cls[0])
    cls_name = model.names[cls_id]

    if cls_name != "person":
        continue

    x_min, y_min, x_max, y_max = box.xyxy[0].tolist()
    conf = float(box.conf[0])

    pt1 = (int(x_min), int(y_min))
    pt2 = (int(x_max), int(y_max))

    cv2.rectangle(img, pt1, pt2, color=(0, 255, 0), thickness=2)
    text_y = max(pt1[1] - 5, 12)  # never above the top edge
    cv2.putText(img, f"person {conf:.2f}", (pt1[0], text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

print(result.orig_shape)
cv2.imwrite("images/firstTest_detected.jpg", img)
print("Saved annotated image.")