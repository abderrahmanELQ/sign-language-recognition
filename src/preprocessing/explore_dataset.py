from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

DATA_PATH = Path("dataset/raw/asl_alphabet_train")

if not DATA_PATH.exists():
    print("data not found")
else:
    classes = [folder for folder in DATA_PATH.iterdir() if folder.is_dir()]
    print(f"number of classes: {len(classes)}")

for folder in classes:
    print(folder.name)