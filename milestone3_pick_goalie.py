from pathlib import Path
import csv
import math

import cv2
import numpy as np
from ultralytics import YOLO


MODEL_NAME = "yolov8s.pt"
CONF_MIN = 0.20     # from milestone 2, lowest real goalie was 0.24

USE_TEST_SET = True     # flip to False to go back to the original 13

if USE_TEST_SET:
    INPUT_DIR = Path("images/m3_test")
    ANSWER_KEY_PATH = Path("results/answer_key_test.csv")
    OUTPUT_DIR = Path("outputs/m3_pick_test")
else:
    INPUT_DIR = Path("images/m2")
    ANSWER_KEY_PATH = Path("results/answer_key.csv")
    OUTPUT_DIR = Path("outputs/m3_pick")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# red ranges for the net frame. red wraps around in HSV so it needs two
RED_LOWER_1 = np.array([0, 120, 70])
RED_UPPER_1 = np.array([10, 255, 255])
RED_LOWER_2 = np.array([170, 120, 70])
RED_UPPER_2 = np.array([179, 255, 255])

MIN_LENGTH_FRACTION = 0.10   # post has to be at least 10% of the image height
MAX_GAP_FRACTION = 0.02      # lets a line jump over a pad covering part of the post
MAX_ANGLE_FROM_VERTICAL = 20
POST_KEEP_FRACTION = 0.6     # anything shorter than 60% of the longest line is probably a jersey


# crease blue
CREASE_LOWER = np.array([90, 40, 100])
CREASE_UPPER = np.array([130, 255, 255])


# how much each clue counts
NET_WEIGHT = 0.6
CREASE_WEIGHT = 0.4
CONF_WEIGHT = 0.1          # small on purpose, mostly just breaks ties

NET_FAR_FRACTION = 0.25    # if you're a quarter of the image away from the post you get 0
CREASE_FULL_RATIO = 0.3
FEET_FRACTION = 0.3        # only check the bottom part of the box for crease



def find_posts(img):
    # finds the red posts and gives back the longest vertical lines
    height = img.shape[0]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask_1 = cv2.inRange(hsv, RED_LOWER_1, RED_UPPER_1)
    mask_2 = cv2.inRange(hsv, RED_LOWER_2, RED_UPPER_2)
    mask = cv2.bitwise_or(mask_1, mask_2)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # only use the outlines, otherwise solid jerseys give tons of fake lines
    edges = cv2.Canny(mask, 50, 150)

    min_length = int(MIN_LENGTH_FRACTION * height)
    max_gap = int(MAX_GAP_FRACTION * height)

    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=60,
                            minLineLength=min_length, maxLineGap=max_gap)


    vertical_lines = []

    if lines is not None:
        for line in lines:
            # flatten because my opencv version gives a flat array instead of nested
            coords = line.flatten()
            x1 = int(coords[0])
            y1 = int(coords[1])
            x2 = int(coords[2])
            y2 = int(coords[3])

            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            angle_from_vertical = math.degrees(math.atan2(dx, dy))   # 0 means straight up and down

            if angle_from_vertical <= MAX_ANGLE_FROM_VERTICAL:
                length = math.sqrt(dx * dx + dy * dy)
                vertical_lines.append((x1, y1, x2, y2, length))

    if len(vertical_lines) == 0:
        return []


    # the real posts are always way longer than the junk lines on jerseys
    longest = 0
    for line in vertical_lines:
        if line[4] > longest:
            longest = line[4]

    posts = []
    for line in vertical_lines:
        if line[4] >= POST_KEEP_FRACTION * longest:
            posts.append(line)

    return posts



def find_crease(img):
    # white where it's crease blue, black everywhere else
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, CREASE_LOWER, CREASE_UPPER)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)    # gets rid of little specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)   # fills in small holes

    return mask


def point_to_box_distance(px, py, x_min, y_min, x_max, y_max):
    # how far a point is from a box. if it's inside the box it's just 0
    dx = 0
    if px < x_min:
        dx = x_min - px
    elif px > x_max:
        dx = px - x_max

    dy = 0
    if py < y_min:
        dy = y_min - py
    elif py > y_max:
        dy = py - y_max

    return math.sqrt(dx * dx + dy * dy)


def post_to_box_distance(post, x_min, y_min, x_max, y_max):
    # I just walk along the post and check a bunch of points,
    # easier than doing the actual line-to-rectangle math
    x1 = post[0]
    y1 = post[1]
    x2 = post[2]
    y2 = post[3]

    smallest = None
    steps = 20

    for i in range(steps + 1):
        t = i / steps
        px = x1 + t * (x2 - x1)
        py = y1 + t * (y2 - y1)

        distance = point_to_box_distance(px, py, x_min, y_min, x_max, y_max)
        if smallest is None or distance < smallest:
            smallest = distance

    return smallest



def load_answer_key(path):
    # turns the csv into something like {"butterfly1.jpg": [1], "crowd1.jpg": [4, 6, 8]}
    answers = {}

    with open(path) as file:
        reader = csv.DictReader(file)
        for row in reader:
            text = row["goalie_box"]
            numbers = []

            if text != "none":
                for part in text.split(";"):    # some images have the goalie in more than one box
                    numbers.append(int(part))

            answers[row["image"]] = numbers

    return answers




# ---------- actually running everything ----------

model = YOLO(MODEL_NAME)
answers = load_answer_key(ANSWER_KEY_PATH)

image_paths = []
for path in INPUT_DIR.iterdir():
    extension = path.suffix.lower()
    if extension == ".jpg" or extension == ".jpeg" or extension == ".png":
        image_paths.append(path)

image_paths.sort()


correct_count = 0
total_count = 0

for path in image_paths:
    img = cv2.imread(str(path))
    height = img.shape[0]
    width = img.shape[1]

    results = model(str(path), conf=CONF_MIN, verbose=False)
    result = results[0]

    posts = find_posts(img)
    crease = find_crease(img)

    print(f"{path.name}: {len(posts)} post lines, {cv2.countNonZero(crease)} crease pixels")


    person_boxes = []
    best_number = None
    best_score = -1

    person_number = 0

    for box in result.boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        if cls_name != "person":
            continue

        # numbering has to match milestone2_batch or the answer key won't line up
        person_number = person_number + 1
        conf = float(box.conf[0])

        coords = box.xyxy[0].tolist()
        x_min = int(coords[0])
        y_min = int(coords[1])
        x_max = int(coords[2])
        y_max = int(coords[3])


        # --- net score ---
        # three things: close to a post, at the same height as the net, and about net-sized
        net_score = 0.0
        closeness = 0.0
        vertical_overlap = 0.0
        size_factor = 0.0

        if len(posts) > 0:
            closest = None
            for post in posts:
                distance = post_to_box_distance(post, x_min, y_min, x_max, y_max)
                if closest is None or distance < closest:
                    closest = distance

            far_distance = NET_FAR_FRACTION * width
            closeness = 1 - closest / far_distance
            if closeness < 0:
                closeness = 0.0

            # where the net is vertically, from the top of the highest post line to the bottom of the lowest
            post_top = None
            post_bottom = None
            for post in posts:
                top = min(post[1], post[3])
                bottom = max(post[1], post[3])
                if post_top is None or top < post_top:
                    post_top = top
                if post_bottom is None or bottom > post_bottom:
                    post_bottom = bottom
            post_height = post_bottom - post_top

            # how much of the person is at the same height as the net
            overlap_top = y_min
            if post_top > overlap_top:
                overlap_top = post_top
            overlap_bottom = y_max
            if post_bottom < overlap_bottom:
                overlap_bottom = post_bottom

            overlap = overlap_bottom - overlap_top
            if overlap < 0:
                overlap = 0

            box_height = y_max - y_min
            vertical_overlap = overlap / box_height

            # someone at the net should look at least half as tall as the post
            # tiny boxes are people way farther away, like fans
            size_factor = box_height / (0.5 * post_height)
            if size_factor > 1:
                size_factor = 1.0

            net_score = closeness * vertical_overlap * size_factor


        # --- crease score ---
        # only looking at the feet, so a blue jersey up top doesn't count
        feet_top = int(y_max - FEET_FRACTION * (y_max - y_min))
        feet_area = crease[feet_top:y_max, x_min:x_max]
        feet_pixel_count = feet_area.shape[0] * feet_area.shape[1]

        crease_score = 0.0
        if feet_pixel_count > 0:
            crease_ratio = cv2.countNonZero(feet_area) / feet_pixel_count
            crease_score = crease_ratio / CREASE_FULL_RATIO
            if crease_score > 1:
                crease_score = 1.0


        # if there's no net and no crease, everyone gets 0 for those
        # and it just ends up picking whoever YOLO was most sure about
        score = NET_WEIGHT * net_score + CREASE_WEIGHT * crease_score + CONF_WEIGHT * conf

        print(f"  #{person_number}  conf={conf:.2f}  close={closeness:.2f}  overlap={vertical_overlap:.2f}  size={size_factor:.2f}  net={net_score:.2f}  crease={crease_score:.2f}  score={score:.2f}")

        person_boxes.append((person_number, x_min, y_min, x_max, y_max))

        if score > best_score:
            best_score = score
            best_number = person_number


    # check against the answer key
    correct_numbers = []
    if path.name in answers:
        correct_numbers = answers[path.name]

    total_count = total_count + 1

    if best_number is not None and best_number in correct_numbers:
        correct_count = correct_count + 1
        verdict = "CORRECT"
    else:
        verdict = "WRONG"

    print(f"  -> picked #{best_number}, answer key {correct_numbers}: {verdict}")
    print()



    # ------------ drawing -----------
    scale = width / 1000
    if scale < 0.7:
        scale = 0.7

    thick = int(3 * scale)
    if thick < 1:
        thick = 1

    output = img.copy()

    # light pink tint on the crease so I can see what it found
    tinted = output.copy()
    tinted[crease > 0] = (255, 0, 255)
    output = cv2.addWeighted(output, 0.75, tinted, 0.25, 0)

    for post in posts:
        cv2.line(output, (post[0], post[1]), (post[2], post[3]), (0, 255, 0), thick)


    # gray = everyone, yellow = real goalie, green/red = what it picked
    for person in person_boxes:
        number = person[0]
        pt1 = (person[1], person[2])
        pt2 = (person[3], person[4])

        if number == best_number:
            if verdict == "CORRECT":
                color = (0, 255, 0)
            else:
                color = (0, 0, 255)
            cv2.rectangle(output, pt1, pt2, color, thick * 2)
            label = f"PICK #{number}"

        elif number in correct_numbers:
            color = (0, 255, 255)
            cv2.rectangle(output, pt1, pt2, color, thick)
            label = f"KEY #{number}"

        else:
            color = (160, 160, 160)
            cv2.rectangle(output, pt1, pt2, color, 1)
            label = f"#{number}"

        # if the box is at the very top, put the label inside so it doesn't get cut off
        text_y = pt1[1] - 8
        if text_y < 20:
            text_y = pt1[1] + 25

        cv2.putText(output, label, (pt1[0], text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, color, thick)


    if verdict == "CORRECT":
        verdict_color = (0, 255, 0)
    else:
        verdict_color = (0, 0, 255)

    cv2.putText(output, verdict, (20, int(50 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5 * scale, verdict_color, thick * 2)

    cv2.imwrite(str(OUTPUT_DIR / path.name), output)



print(f"Correct: {correct_count}/{total_count}")
print(f"saved images to {OUTPUT_DIR}/")