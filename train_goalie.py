from ultralytics import YOLO


# Start from the COCO-trained small model and teach it a new class: goalie
model = YOLO("yolov8s.pt")

model.train(
    data="datasets/goalie/data.yaml",
    epochs=50,          # passes over the whole training set
    imgsz=640,          # images are resized to this before training, same as normal inference
    batch=8,           # images processed at once; lower this if it runs out of memory
    patience=15,        # stop early if val results don't improve for 15 epochs in a row
    device="mps",       # Mac GPU. Use "cpu" instead if this gives an error
    project="runs",
    name="goalie_v1",
)