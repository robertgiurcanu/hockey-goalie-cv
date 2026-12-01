# Milestone 4: Fine-Tuning a Goalie Detector

## Goal

The rule-based picker from Milestone 3 got 11 of 13 images right on the set I developed it on, but only 4 of 8 on new images. Its rules depended on things that change from arena to arena, like crease color and lighting. The goal of this milestone was to train YOLO to recognize goalies directly, then compare it against the rules on the same 21 images.

## Dataset

I collected 423 images: 392 from online sources across many leagues, arenas, lighting conditions and camera angles, and 31 frames from my own sessions (about 7%). I kept my own share small so the model wouldn't learn to associate "goalie" with my specific gear. I also included 20 images with no goalie at all (skaters at center ice, faceoffs, empty nets) so the model learns that skaters and referees aren't goalies.

I labeled everything in Label Studio with a single class, `goalie`. The labeling rules were:

- the box covers the mask, body, glove, blocker and pads, but not the stick
- if the goalie is partly blocked, the box covers only the visible part
- if reaching an outstretched glove would mean boxing most of another player, the box covers the goalie's main body instead
- images with no goalie are submitted with no box

The data was split 80/20 into 339 training and 84 validation images. All 31 of my own frames went into training, since they're very similar to each other and having some in validation would inflate the score. None of the 21 images used to evaluate the Milestone 3 rules were used for training or validation. One training image turned out to be corrupt and was skipped, so 338 were actually used.

## Training

I fine-tuned `yolov8s` (pretrained on COCO) for 50 epochs at 640 px on my MacBook Air's GPU (Apple M1). A batch size of 16 ran out of memory and slowed to a crawl, so I used a batch size of 8. Training took about 1.6 hours.

Final validation results for the best checkpoint:

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.946 | 0.735 | 0.867 | 0.618 |

The validation scores leveled off around epoch 35 to 40 while the training loss kept falling, and the validation loss didn't rise again at the end, so the model wasn't overfitting badly by the time training stopped. Precision is noticeably higher than recall: when the model draws a goalie box it is almost always right, but it misses some goalies, mostly in hard cases.

## Evaluation on the original 21 images

To compare fairly with Milestone 3, I ran the fine-tuned model on the same 13 tuning images and 8 held-out images and took its single most confident goalie box. A pick counts as correct if it overlaps the answer-key goalie box by at least 50% (IoU ≥ 0.5).

The answer keys store box numbers from stock YOLO, so the evaluation script re-runs stock YOLO with the original settings to recover where those boxes are. One side effect is that some answer-key boxes are partial, which matters for one of the results below.

| Image set | Automatic score (IoU ≥ 0.5) | After checking each miss by eye |
|---|---|---|
| Tuning set (13) | 11/13 | 12/13 |
| Held-out set (8) | 7/8 | 7/8 |
| Overall | 18/21 | 19/21 |

I checked the three automatic misses by looking at the images:

- **butterfly3:** the model boxed the whole goalie, but the answer-key box from stock YOLO only covered his head and chest, so the overlap was low (0.13). The model was right here; the answer key wasn't.
- **overlap1:** the model drew one box around both the goalie and the player screening him (IoU 0.48). This is a real miss.
- **crowd2_m3:** the goalie was lying in a pileup, and the model's box included the players lying on top of him (IoU 0.49). Also a real miss, though a close one.

## Comparison with the rules

| Method | Tuning set (13) | Held-out set (8) |
|---|---|---|
| Hand-made rules (Milestone 3) | 11/13 | 4/8 |
| Fine-tuned model | 12/13 | 7/8 |

The difference is on the held-out images. Every held-out image the rules got wrong for arena-specific reasons is now correct: the goalie centered between the posts (crowd3_m3), the fans picked because of purple board trim (screen1_m3), and the pink lighting that flooded the crease mask (sideview_m3). The model also fixed the fan near the post (rvh1) and the faded net (standup2) from the tuning set.

## What I learned

The model generalizes better because it learned what a goalie looks like instead of relying on the rink around him. The rules needed the crease to be a certain color and the posts to be found cleanly; the model just needed to see pads, a blocker and a mask.

Both remaining misses are the same kind of failure: when another player overlaps the goalie in a screen or a pileup, the model sometimes boxes them together. That points directly at what to add next time, which is more training images of screens and pileups, labeled tightly around just the goalie. In video this should matter less, since screens usually last only a second or two and tracking can carry the goalie's position through them.

The evaluation also showed a weakness in my answer keys. Using stock YOLO's boxes as the reference was convenient, but some of those boxes were partial. For future evaluations I'd label test images by hand with the same rules as the training data.

## Next step

To run the detector on video and track the goalie through a clip, as the first step toward analyzing the goals scored against me.
