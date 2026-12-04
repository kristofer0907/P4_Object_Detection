import os, sys, numpy as np, cv2
from multiprocessing import Pool
from utils import IMG_DIR, get_splits, load_annotation, iou_many

def propose(args):
    xml, mode = args
    cv2.setNumThreads(1)
    fn, gts = load_annotation(xml)
    img = cv2.imread(os.path.join(IMG_DIR, fn))
    h, w = img.shape[:2]
    s = 500 / max(h, w)
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(cv2.resize(img, (round(w * s), round(h * s))))
    ss.switchToSelectiveSearchFast() if mode == "fast" else ss.switchToSelectiveSearchQuality()
    r = ss.process().astype(np.float32)
    boxes = np.stack([r[:, 0], r[:, 1], r[:, 0] + r[:, 2], r[:, 1] + r[:, 3]], 1) / s
    return gts, boxes

if __name__ == "__main__":
    train, _, _ = get_splits()
    names = train[:50]
    with Pool(int(os.environ.get("LSB_DJOB_NUMPROC", 4))) as p:
        for mode in ["fast", "quality"]:
            res = p.map(propose, [(n, mode) for n in names])
            print(f"{mode}: {np.mean([len(b) for _, b in res]):.0f} proposals/image")
            for N in [1000, 2000, None]:
                best = np.array([iou_many(g, b[:N]).max() for gts, b in res for g in gts])
                print(f"  N={N or 'all'}: recall={(best >= 0.5).mean():.3f}  MABO={best.mean():.3f}")
