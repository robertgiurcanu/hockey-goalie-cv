# Milestone 2: Goalie Detection Evaluation

## Question
Can a stock COCO-trained YOLOv8 "person" detector reliably find hockey goalies, and which model size is the best trade-off?

## Method
- 13 hockey images covering butterfly, stand-up, RVH, slide, desperation, crowded crease and screened situations (8 easy, 2 medium, 3 hard).
- Ran `milestone2_batch.py` with `yolov8n`, `yolov8s` and `yolov8m` at a confidence cutoff of 0.10, so weak detections were not silently dropped (the YOLO default is 0.25).
- For each image, identified the goalie's box by eye and recorded its confidence. Where the goalie had more than one box, all values were recorded; the summary uses the highest.
- Inference times measured on a MacBook Air CPU.

Raw data: `milestone2_results.csv`

## Results

| | yolov8n | yolov8s | yolov8m |
|---|---|---|---|
| Goalie found (any box ≥ 0.10) | 13/13 | 13/13 | 13/13 |
| Goalie ≥ 0.50 | 9/13 | 11/13 | 11/13 |
| Goalie ≥ 0.25 (YOLO default) | 12/13 | 12/13 | 13/13 |
| Median confidence | 0.77 | 0.81 | 0.77 |
| Lowest confidence | 0.24 | 0.24 | 0.46 |
| Avg. confidence, easy images | 0.75 | 0.85 | 0.83 |
| Avg. confidence, hard images | 0.43 | 0.59 | 0.54 |
| Avg. inference time | 44 ms | 77 ms | 168 ms |

## Findings
1. No model missed the goalie in any image. Fine-tuning is not needed at this stage.
2. `yolov8n` is weak on hard cases (crowd2: 0.24, overlap1: 0.36).
3. `yolov8s` gives the biggest improvement on hard images (0.43 → 0.59 average) at under twice the cost of nano. `yolov8m` is not clearly better and is more than twice as slow as `yolov8s`.
4. The weakest real goalie detection was 0.24, so the default 0.25 cutoff would have lost the goalie twice.
5. The main remaining problem is duplicate and merged boxes: crowd2 (two boxes on one goalie) and overlap1 (joined boxes; 4 boxes from `yolov8s`).
6. Caveat: 13 images is a small sample. Single images can swing unexpectedly (butterfly3: n 0.36, s 0.24, m 0.77).

## Decision
- Model: `yolov8s`
- Confidence cutoff: 0.20
- Next (Milestone 3): pick out the goalie automatically from the person boxes, and handle duplicate and merged boxes. This table serves as the answer key.