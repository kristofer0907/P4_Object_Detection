import os, pickle, sys
import cv2, numpy as np
from multiprocessing import Pool
from utils import ANN_DIR, IMG_DIR, load_annotation

MAX_SIDE, KEEP = 500, 2000   # lecture 11: longest side ~500, fast mode

def propose(xml_name):
    cv2.setNumThreads(1)
    fn, _ = load_annotation(xml_name)
    img = cv2.imread(os.path.join(IMG_DIR, fn))
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    small = cv2.resize(img, (round(w * s), round(h * s)))
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(small)
    ss.switchToSelectiveSearchFast()
    r = ss.process()[:KEEP].astype(np.float32)          # x, y, w, h
    boxes = np.stack([r[:, 0], r[:, 1], r[:, 0] + r[:, 2], r[:, 1] + r[:, 3]], 1) / s
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return fn, boxes

if __name__ == "__main__":
    names = sorted(n for n in os.listdir(ANN_DIR) if n.endswith(".xml"))
    if len(sys.argv) > 1:                       # quick test: python proposals.py 3
        names = names[: int(sys.argv[1])]
    with Pool(int(os.environ.get("LSB_DJOB_NUMPROC", 4))) as p:
        out = dict(p.map(propose, names, chunksize=4))
    pickle.dump(out, open("proposals.pkl", "wb"))
    print(len(out), "images;", "example:", next(iter(out.values())).shape)
