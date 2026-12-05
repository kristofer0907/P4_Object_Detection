import os
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_ROOT = "/dtu/datasets1/02516/potholes"
ANN_DIR = os.path.join(DATA_ROOT, "annotations")   # or "annotations" for your 10-file test copy
IMG_DIR = os.path.join(DATA_ROOT, "images")


def load_annotation(xml_name, ann_dir=None):
    """xml_name like 'potholes261.xml'. Returns (image filename, (K,4) boxes [x1,y1,x2,y2])."""
    root = ET.parse(os.path.join(ann_dir or ANN_DIR, xml_name)).getroot()
    filename = root.find("filename").text
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        boxes.append([float(bb.find(t).text) for t in ("xmin", "ymin", "xmax", "ymax")])
    return filename, np.array(boxes, dtype=np.float32).reshape(-1, 4)


def get_splits(val_size=0.2, seed=42, ann_dir=None):
    """Returns train, val, test lists of xml names. Test split follows the professor (0.1, seed 42)."""
    names = sorted(n for n in os.listdir(ann_dir or ANN_DIR) if n.endswith(".xml"))
    df = pd.DataFrame({"xml": names})
    trainval, test = train_test_split(df, test_size=0.1, random_state=42)
    train, val = train_test_split(trainval, test_size=val_size, random_state=seed)
    return list(train["xml"]), list(val["xml"]), list(test["xml"])

def iou(a,b):
    """a,b: [x1,y1,x2,y2]. Returns intersection area/union area"""
    
    ix1 = max([a[0],b[0]])
    ix2 = min([a[2],b[2]])
    iy1 = max([a[1],b[1]])
    iy2 = min([a[3],b[3]])
    width = ix2-ix1
    height = iy2-iy1
    width = max(0, ix2 - ix1)
    height = max(0, iy2 - iy1)

    area_a = ((a[0]-a[2]) * (a[1]-a[3])) 
    area_b = ((b[0]-b[2]) * (b[1]-b[3])) 
    
    inter = width * height
    union = area_a + area_b - inter

    return inter/union

def iou_many(gt, boxes):
    """gt: [x1,y1,x2,y2]; boxes: (N,4). Returns (N,) IoUs."""
    ix1 = np.maximum(gt[0], boxes[:, 0])
    iy1 = np.maximum(gt[1], boxes[:, 1])
    ix2 = np.minimum(gt[2], boxes[:, 2])
    iy2 = np.minimum(gt[3], boxes[:, 3])
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area_gt = (gt[2] - gt[0]) * (gt[3] - gt[1])
    area_b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area_gt + area_b - inter)

if __name__ == "__main__":
    full_run = True
    if full_run == True:
        tr, va, te = get_splits()
        print("train/val/test:", len(tr), len(va), len(te))
        print("overlap with test:", set(tr) & set(te), set(va) & set(te))   # both set()

        fn, boxes = load_annotation(tr[0])
        print(fn, boxes.shape)
        print(boxes)
    print(iou([0,0,10,10], [0,0,10,10]))    # 1.0
    print(iou([0,0,10,10], [5,0,15,10]))    # 0.333
    print(iou([0,0,10,10], [20,20,30,30]))  # 0.0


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
