# Milestone 3: Picking Out the Goalie

## Goal

YOLO only knows "person", so in a typical frame it returns the goalie along with every skater, referee and sometimes fans in the stands. The goal of this milestone was to write logic that looks at all the person boxes in an image and picks the one that is the goalie, without training anything.

Everything here uses `yolov8s` with a confidence cutoff of 0.20, the settings chosen in Milestone 2.

## Answer key

Before writing any logic I made an answer key (`results/answer_key.csv`) listing which box is the goalie in each of the 13 Milestone 2 images. Box numbers come from `milestone2_batch.py` at the same model and cutoff, since YOLO numbers boxes by confidence and the numbers change if either setting changes.

Some images have more than one box on the goalie (duplicate detections), so any of them counts as correct. One box in overlap1 covered both the goalie and the player screening him; I removed it from the key after the first run, since picking a merged box isn't really picking the goalie.

I also recorded whether the crease and the net were visible in each image:

| | Visible | Partial | Not visible |
|---|---|---|---|
| Crease | 5 | 5 | 3 |
| Net | 8 | 4 | 1 |

## What I tried

**1. Crease by color.** The first idea was that the goalie is whoever is standing in the blue crease. I converted each image to HSV and kept pixels in a light-blue range. It found the crease well when it was visible, but it was only fully visible in 5 of the 13 images, and it also picked up teal jerseys, ice logos, boards and stick tape.

**2. Net by red regions and thickness.** The net was visible in more images, so I switched to the red net frame as the main clue. I found red regions and kept the "thin" ones, using 2 × area / perimeter as a thickness estimate. It found the net in most images, but red jerseys passed too, because their jagged outlines inflate the perimeter and make them look thin.

**3. Net by straight lines (Hough transform).** A post is a straight line and a jersey isn't, so I ran `cv2.HoughLinesP` on the red mask and kept near-vertical lines. Posts were found well, but large solid red areas produced lots of false lines, since a straight line fits through any solid shape.

**4. Removing solid areas first (top-hat).** I tried a morphological top-hat to remove thick red areas before looking for lines. That cut down the jersey lines, but it also removed posts in close-up shots, where the post is thick on screen.

**5. Straight lines on the outlines (Canny + Hough).** Running Hough on the edges of the red regions instead of the filled regions worked best. A post gives two long straight edges no matter how thick it is, while jerseys mostly give short curvy ones. A few false lines remained, but the real posts were consistently the longest vertical lines in the image, so I kept only lines at least 60% as long as the longest one.

## Final method

`milestone3_pick_goalie.py` scores every person box and picks the highest:

- **Net score (weight 0.6)** = closeness to a post × vertical overlap with the net × size relative to the net. Closeness is 1 when the box touches a post and 0 when it's a quarter of the image width away. Vertical overlap is how much of the person sits at the same height as the posts. Size checks that the person is at least half as tall as the post, which filters out people far away, including fans.
- **Crease score (weight 0.4)** = how much of the bottom 30% of the box (the feet) is crease-blue.
- **Confidence (weight 0.1)** = YOLO's confidence, mostly as a tie-breaker. If no net or crease is found, everyone scores 0 on those and the most confident person gets picked.

The overlap and size terms were added after the first version picked a sprawled skater whose box reached the bottom of a post, and a fan sitting behind the glass near the top of a post.

## Results

| Image set | Correct |
|---|---|
| Tuning set (the 13 images I developed against) | 11/13 |
| Held-out test set (8 new images, settings unchanged) | 4/8 |

The tuning set misses were butterfly3, where the goalie only got a weak, partial box (head and chest) and the crease was too pale to detect, and overlap1, where the box closest to the post was the merged goalie-plus-skater box.

The held-out set was collected after the method was finished and run without changing any settings (`results/answer_key_test.csv`). The four misses:

- **crowd2:** the goalie was lying down in a pileup, mostly below where the posts end, so his overlap score was low. A skater standing in the net mouth won.
- **crowd3:** the goalie was centered between the posts, not touching either one, and a skater standing just outside a post scored as closer.
- **screen1:** a purple stripe along the top of the boards counted as crease under the feet of fans in the stands, and a red ad produced a false post. A fan was picked.
- **sideview:** pink arena lighting turned over a million pixels into "crease", including the stands and the players. Only one post was found.

## What I learned

The drop from 85% to 50% is the main result of this milestone. Every rule was built from patterns in the 13 tuning images, and each one held for those images but didn't hold in general. The crease color depends on the arena's lighting, "close to a post" doesn't describe a goalie centered in the net or lying down, and the post detector still lets through red ads and partial frames.

More rules could fix these specific cases, but the 8 test images have now been seen, so any fix based on them would need yet another test set to be trusted. The better path is to let a model learn what a goalie looks like instead of describing the rink around him.

## Next step

Fine-tune YOLO on a dataset of labeled goalie images so it can detect "goalie" directly, then compare it against this rule-based method on the same 21 images. None of those 21 images will be used for training.
