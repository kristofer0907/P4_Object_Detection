import os
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_ROOT = "/dtu/datasets1/02516/potholes"
ANN_DIR = os.path.join(DATA_ROOT, "annotations")   # or "annotations" for your 10-file test copy
IMG_DIR = os.path.join(DATA_ROOT, "images")


def load_annotation(xml_name):
    """xml_name like 'potholes261.xml'. Returns (image filename, (K,4) boxes [x1,y1,x2,y2])."""
    root = ET.parse(os.path.join(ANN_DIR, xml_name)).getroot()
    filename = root.find("filename").text
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        boxes.append([float(bb.find(t).text) for t in ("xmin", "ymin", "xmax", "ymax")])
    return filename, np.array(boxes, dtype=np.float32).reshape(-1, 4)


def get_splits(val_size=0.2, seed=42):
    """Returns train, val, test lists of xml names. Test split follows the professor (0.1, seed 42)."""
    names = sorted(n for n in os.listdir(ANN_DIR) if n.endswith(".xml"))
    df = pd.DataFrame({"xml": names})
    trainval, test = train_test_split(df, test_size=0.1, random_state=42)
    train, val = train_test_split(trainval, test_size=val_size, random_state=seed)
    return list(train["xml"]), list(val["xml"]), list(test["xml"])


if __name__ == "__main__":
    tr, va, te = get_splits()
    print("train/val/test:", len(tr), len(va), len(te))
    print("overlap with test:", set(tr) & set(te), set(va) & set(te))   # both set()

    fn, boxes = load_annotation(tr[0])
    print(fn, boxes.shape)
    print(boxes)
#/dtu/datasets1/02516/potholes

#<potholesxxx.png>
#<size>
    #<width>
    #<height>
    #<depth>
#<object>
#   <pothole>
#



# File:
# Folder:
