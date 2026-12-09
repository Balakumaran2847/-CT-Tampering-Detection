
from pathlib import Path
import csv
import pydicom
import numpy as np
import cv2

DATA = Path(r"C:\Users\thasl\Downloads\DEEPFAKE\data\Tampered Scans")
OUTPUT = Path(r"D:\CT_TAMPERING_DETECTOR\dataset")
OUTPUT.mkdir(parents=True, exist_ok=True)

with open(DATA / "labels_exp1.csv", newline="") as f:
    rows = list(csv.DictReader(f))

saved = 0

for row in rows:
    if row["type"] not in ("TB", "TM"):
        continue

    patient = row["uuid"]
    slice_no = int(row["slice"])
    path = DATA / "Experiment 1 - Blind" / patient / f"{slice_no}.dcm"

    if not path.exists():
        continue

    try:
        image = pydicom.dcmread(path).pixel_array.astype(np.float32)
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        image = image.astype(np.uint8)

        output = OUTPUT / f"legitimate_{patient}_{slice_no}.png"
        cv2.imwrite(str(output), image)
        saved += 1
    except Exception as e:
        print(f"Skipped {patient}/{slice_no}: {e}")

print(f"Saved {saved} legitimate images.")
