import os
import cv2
import matplotlib
matplotlib.use("Agg")                 # no screen on the HPC
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from utils import IMG_DIR, get_splits, load_annotation

train, _, _ = get_splits()
names = train[:6]                     # swap in hand-picked names for variety

fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, xml_name in zip(axes.ravel(), names):
    fn, boxes = load_annotation(xml_name)
    img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, fn)), cv2.COLOR_BGR2RGB)
    ax.imshow(img)
    for x1, y1, x2, y2 in boxes:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="red", linewidth=2))
    ax.set_title(f"{fn} ({len(boxes)} potholes)", fontsize=9)
    ax.axis("off")

plt.tight_layout()
plt.savefig("gt_examples.png", dpi=150)
print("saved gt_examples.png")
