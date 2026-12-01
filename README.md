# hockey-goalie-cv

Detecting and tracking hockey goalies in video using YOLOv8 and OpenCV, with the goal of analyzing the goals scored against me: where shots come from, what angle, and where I was in my crease.

## Progress

- [x] Milestone 1: detect people in a single image
- [x] Milestone 2: compare model sizes on goalie images
- [x] Milestone 3: pick out the goalie with hand-made rules (net + crease)
- [x] Milestone 4: fine-tune a goalie detector
- [ ] Milestone 5: run the detector on video and track the goalie
- [ ] Milestone 6: tag goals against (shot location, where it went in)
- [ ] Milestone 7: goals-against analysis

## Results so far

**Model choice (Milestone 2).** I tested yolov8n, yolov8s and yolov8m on 13 goalie images. All three found the goalie in every image, and yolov8s gave the best balance of confidence and speed. I'm using it with a confidence cutoff of 0.20, since the default of 0.25 missed the goalie in two images.

| Model | Found | Conf >= 0.50 | Lowest conf | Avg time |
|---|---|---|---|---|
| yolov8n | 13/13 | 9/13 | 0.24 | 44 ms |
| yolov8s | 13/13 | 11/13 | 0.24 | 77 ms |
| yolov8m | 13/13 | 11/13 | 0.46 | 168 ms |

**Picking out the goalie (Milestones 3 and 4).** Stock YOLO only detects "person", so I first wrote rules to pick out the goalie using the red net posts and the blue crease. They worked on the images I developed them on but broke on new arenas, where crease color and lighting were different. I then collected and labeled 423 images and fine-tuned yolov8s to detect goalies directly. On the same test images:

| Method | Tuning images | New images |
|---|---|---|
| Hand-made rules | 11/13 | 4/8 |
| Fine-tuned model | 12/13 | 7/8 |

The fine-tuned model reached 0.867 mAP50 on its validation set. Its remaining misses are screens and pileups, where it sometimes boxes the goalie together with an overlapping player.

Details are in results/MILESTONE2.md, results/MILESTONE3.md and results/MILESTONE4.md. The raw data and answer keys are in results/.

## Setup

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Model weights for the stock YOLO models download automatically the first time you run a script. Images, the training dataset and the trained weights aren't included in this repo.

## Running

```
python3 milestone1_detect.py
python3 milestone2_batch.py
python3 milestone3_crease.py
python3 milestone3_net.py
python3 milestone3_pick_goalie.py
python3 prepare_dataset.py
python3 train_goalie.py
python3 evaluate_goalie_model.py
```

milestone3_pick_goalie.py runs on images/m2/ by default. Set USE_TEST_SET = True at the top to run it on the held-out test images instead. prepare_dataset.py expects a YOLO export from Label Studio in labelstudio_export/.
