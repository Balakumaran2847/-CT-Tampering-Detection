
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"

for label in ("tampered", "legitimate"):
    (DATASET / label).mkdir(exist_ok=True)

for file in DATASET.glob("tampered_*.png"):
    shutil.move(str(file), str(DATASET / "tampered" / file.name))

for file in DATASET.glob("legitimate_*.png"):
    shutil.move(str(file), str(DATASET / "legitimate" / file.name))

print("Dataset organized successfully.")

for folder in ("tampered", "legitimate"):
    print(folder, len(list((DATASET / folder).glob("*.png"))))
