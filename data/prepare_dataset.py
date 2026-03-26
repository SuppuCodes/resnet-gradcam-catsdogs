import os
import shutil
import random

#  THIS is your raw images folder
SOURCE_DIR = "train"   # folder where cat.xxx.jpg & dog.xxx.jpg exist

# output folder
BASE_DIR = "dataset"

train_ratio = 0.8

# create folders
for split in ["train", "test"]:
    for cls in ["cats", "dogs"]:
        os.makedirs(os.path.join(BASE_DIR, split, cls), exist_ok=True)

# get files
cat_files = [f for f in os.listdir(SOURCE_DIR) if f.startswith("cat")]
dog_files = [f for f in os.listdir(SOURCE_DIR) if f.startswith("dog")]

random.shuffle(cat_files)
random.shuffle(dog_files)

def split_files(files):
    split_idx = int(len(files) * train_ratio)
    return files[:split_idx], files[split_idx:]

cat_train, cat_test = split_files(cat_files)
dog_train, dog_test = split_files(dog_files)

def move_files(files, split, cls):
    for f in files:
        src = os.path.join(SOURCE_DIR, f)
        dst = os.path.join(BASE_DIR, split, cls, f)
        shutil.copy(src, dst)

move_files(cat_train, "train", "cats")
move_files(cat_test, "test", "cats")
move_files(dog_train, "train", "dogs")
move_files(dog_test, "test", "dogs")

print("Dataset prepared successfully!")