# hockey-goalie-cv

Detecting and tracking hockey goalies in broadcast footage using YOLOv8 and OpenCV.

## Progress

- [x] Milestone 1: detect people in a single image
- [x] Milestone 2: compare model sizes on goalie images
- [ ] Milestone 3: pick out the goalie automatically
- [ ] Milestone 4: run on video
- [ ] Milestone 5: track the goalie across frames
- [ ] Milestone 6: analyze goalie movement

## Results so far

I tested yolov8n, yolov8s and yolov8m on 13 goalie images (butterfly, stand-up, RVH, screens, scrambles). All three found the goalie in every image. yolov8s gave the best balance of confidence and speed, so I'm using it going forward with a confidence cutoff of 0.20, since the default of 0.25 missed the goalie in two images.

| Model | Found | Conf >= 0.50 | Lowest conf | Avg time |
|---|---|---|---|---|
| yolov8n | 13/13 | 9/13 | 0.24 | 44 ms |
| yolov8s | 13/13 | 11/13 | 0.24 | 77 ms |
| yolov8m | 13/13 | 11/13 | 0.46 | 168 ms |

Details are in results/MILESTONE2.md and the raw data is in results/milestone2_results.csv.

## Setup

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Model weights download automatically the first time you run a script. Images aren't included, so add your own to images/ (Milestone 1) and images/m2/ (Milestone 2).

## Running

```
python3 milestone1_detect.py
python3 milestone2_batch.py
```
