# hockey-goalie-cv

Detecting and tracking hockey goalies in broadcast footage using YOLOv8 and OpenCV.

## Progress

- [x] Milestone 1: detect people in a single image
- [x] Milestone 2: compare model sizes on goalie images
- [x] Milestone 3: pick out the goalie with hand-made rules (net + crease)
- [ ] Milestone 4: fine-tune a goalie detector
- [ ] Milestone 5: run on video
- [ ] Milestone 6: track the goalie across frames
- [ ] Milestone 7: analyze goalie movement

## Results so far

**Model choice (Milestone 2).** I tested yolov8n, yolov8s and yolov8m on 13 goalie images (butterfly, stand-up, RVH, screens, scrambles). All three found the goalie in every image. yolov8s gave the best balance of confidence and speed, so I'm using it going forward with a confidence cutoff of 0.20, since the default of 0.25 missed the goalie in two images.

| Model | Found | Conf >= 0.50 | Lowest conf | Avg time |
|---|---|---|---|---|
| yolov8n | 13/13 | 9/13 | 0.24 | 44 ms |
| yolov8s | 13/13 | 11/13 | 0.24 | 77 ms |
| yolov8m | 13/13 | 11/13 | 0.46 | 168 ms |

**Picking the goalie (Milestone 3).** YOLO only detects "person", so I wrote rules to pick out the goalie: find the red net posts with Canny edges and a Hough transform, find the blue crease by color, and score each person on how close they are to the net and how much crease is under their feet. It got 11 of the 13 images I developed it on, but only 4 of 8 new images. The rules depended too much on things that change between arenas, like crease color and lighting, which is why the next step is training a detector that recognizes goalies directly.

| Method | Tuning images | New images |
|---|---|---|
| Hand-made rules | 11/13 | 4/8 |

Details are in results/MILESTONE2.md and results/MILESTONE3.md. The raw data and answer keys are in results/.

## Setup

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Model weights download automatically the first time you run a script. Images aren't included, so add your own to images/ (Milestone 1), images/m2/ (Milestones 2 and 3) and images/m3_test/ (Milestone 3 test set).

## Running

```
python3 milestone1_detect.py
python3 milestone2_batch.py
python3 milestone3_crease.py
python3 milestone3_net.py
python3 milestone3_pick_goalie.py
```

milestone3_pick_goalie.py runs on images/m2/ by default. Set USE_TEST_SET = True at the top to run it on the held-out test images instead.
