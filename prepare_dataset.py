from pathlib import Path
import random
import shutil


EXPORT_DIR = Path("labelstudio_export")
DATASET_DIR = Path("datasets/goalie")

VAL_FRACTION = 0.2
RANDOM_SEED = 42    # fixed seed so the split is the same on every run

# Frames from my own videos. They're very similar to each other, so they all
# stay in train. Otherwise near-duplicates in val would inflate the val score.
MY_FRAMES_FIRST = 201
MY_FRAMES_LAST = 231



# Start from a clean folder so files from a previous run don't get mixed in
if DATASET_DIR.exists():
    shutil.rmtree(DATASET_DIR)

for split in ["train", "val"]:
    (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


all_images = []
for path in (EXPORT_DIR / "images").iterdir():
    extension = path.suffix.lower()
    if extension == ".jpg":
        all_images.append(path)

all_images.sort()
print(f"found {len(all_images)} images in the export")



# Separate my own frames first, since they always go to train
forced_train = []
the_rest = []

for image_path in all_images:
    # Label Studio adds a random prefix to each name (e.g. "00922c9a-image378"),
    # so I take the number that comes after "image"
    number_text = image_path.stem.split("image")[-1]

    is_mine = False
    if number_text.isdigit():
        number = int(number_text)
        if number >= MY_FRAMES_FIRST and number <= MY_FRAMES_LAST:
            is_mine = True

    if is_mine:
        forced_train.append(image_path)
    else:
        the_rest.append(image_path)


# Shuffle the remaining images and use 20% of the total for validation
random.seed(RANDOM_SEED)
random.shuffle(the_rest)

val_count = int(len(all_images) * VAL_FRACTION)
val_images = the_rest[:val_count]
train_images = forced_train + the_rest[val_count:]




def copy_split(images, split):
    box_count = 0
    empty_count = 0

    for image_path in images:
        shutil.copy(image_path, DATASET_DIR / "images" / split / image_path.name)

        label_path = EXPORT_DIR / "labels" / (image_path.stem + ".txt")
        new_label_path = DATASET_DIR / "labels" / split / (image_path.stem + ".txt")

        if label_path.exists():
            shutil.copy(label_path, new_label_path)
            text = label_path.read_text().strip()
        else:
            # Images with no goalie may not have a label file. YOLO expects
            # an empty one, which tells it there's nothing to detect.
            new_label_path.write_text("")
            text = ""

        if text == "":
            empty_count = empty_count + 1
        else:
            box_count = box_count + len(text.splitlines())   # one line per goalie box

    print(f"{split}: {len(images)} images, {box_count} goalie boxes, {empty_count} with no goalie")


copy_split(train_images, "train")
copy_split(val_images, "val")

print(f"({len(forced_train)} of my own frames were kept in train)")   # should be 31



# YOLO reads this file to find the images, labels and class names
yaml_text = f"""path: {DATASET_DIR.resolve()}
train: images/train
val: images/val
names:
  0: goalie
"""
(DATASET_DIR / "data.yaml").write_text(yaml_text)

print(f"wrote {DATASET_DIR / 'data.yaml'}")