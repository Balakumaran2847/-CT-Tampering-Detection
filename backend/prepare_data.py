
from pathlib import Path
import csv
import json
import pydicom
import numpy as np
import cv2

DATA = Path(r"C:\Users\thasl\Downloads\DEEPFAKE\data\Tampered Scans")
OUTPUT = Path(r"D:\CT_TAMPERING_DETECTOR\dataset")
IMAGE_DIR = DATA / "Experiment 1 - Blind"

OUTPUT.mkdir(parents=True, exist_ok=True)

ANNOTATIONS = DATA / "labels_exp1.csv"
METADATA = OUTPUT / "tampered_annotations.json"

with open(ANNOTATIONS, newline="") as f:
    rows = list(csv.DictReader(f))

annotations = {}
saved = 0

for row in rows:
    if row["type"] != "FM":
        continue

    patient = row["uuid"]
    slice_no = int(row["slice"])
    x, y = int(row["x"]), int(row["y"])

    image_path = IMAGE_DIR / patient / f"{slice_no}.dcm"

    if not image_path.exists():
        continue

    try:
        ds = pydicom.dcmread(image_path)
        image = ds.pixel_array.astype(np.float32)

        height, width = image.shape[:2]

        # Convert the original annotation coordinates to image coordinates.
        if not (0 <= x < width and 0 <= y < height):
            print(f"Invalid coordinates: {patient}/{slice_no}")
            continue

        image = cv2.normalize(
            image, None, 0, 255, cv2.NORM_MINMAX
        ).astype(np.uint8)

        output_path = OUTPUT / f"tampered_{patient}_{slice_no}.png"

        if cv2.imwrite(str(output_path), image):
            annotations[output_path.name] = {
                "patient": patient,
                "slice": slice_no,
                "x": x,
                "y": y,
                "width": width,
                "height": height
            }
            saved += 1

    except Exception as e:
        print(f"Skipped {patient}/{slice_no}: {e}")

with open(METADATA, "w") as f:
    json.dump(annotations, f, indent=2)

print(f"Saved {saved} images.")
print(f"Saved annotation coordinates to {METADATA}")
