"""4.1 task 4: label Selective Search proposals by IoU with the ground truth.

Label per proposal:  1 = pothole (best IoU >= 0.5)
                     0 = background (best IoU < 0.3)
                    -1 = ignored (in between, too ambiguous to train on)

Only train and val images are labelled. Test proposals are used unlabelled in 4.3,
where detections are scored against the ground truth directly.

Output labels.pkl: {image filename: {"split", "boxes", "labels", "iou", "gt"}}
"""
import pickle
import numpy as np
from utils import load_annotation, get_splits, iou_many

N_KEEP = 1000            # chosen from the recall plot (proposals.pkl stores 2000)
POS_IOU, NEG_IOU = 0.5, 0.3


def label_image(props, gt):
    """props: (N,4), gt: (K,4), both [x1,y1,x2,y2] in original pixels."""
    if len(gt) == 0:                                   # no potholes: everything is background
        ious = np.zeros((0, len(props)), np.float32)
        best = np.zeros(len(props), np.float32)
    else:
        ious = np.stack([iou_many(g, props) for g in gt])   # (K, N)
        best = ious.max(axis=0)                             # best IoU per proposal
    labels = np.full(len(props), -1, np.int64)
    labels[best >= POS_IOU] = 1
    labels[best < NEG_IOU] = 0
    return labels, best, ious


if __name__ == "__main__":
    proposals = pickle.load(open("proposals.pkl", "rb"))
    train, val, _ = get_splits()

    out = {}
    for split, names in (("train", train), ("val", val)):
        n_pos = n_neg = n_ign = 0
        n_gt = n_gt_covered = 0
        for xml in names:
            fn, gt = load_annotation(xml)
            props = proposals[fn][:N_KEEP]
            labels, best, ious = label_image(props, gt)
            out[fn] = {"split": split, "boxes": props, "labels": labels, "iou": best, "gt": gt}

            n_pos += int((labels == 1).sum())
            n_neg += int((labels == 0).sum())
            n_ign += int((labels == -1).sum())
            n_gt += len(gt)
            if len(gt):                                  # GT boxes with >= 1 positive proposal
                n_gt_covered += int((ious.max(axis=1) >= POS_IOU).sum())

        total = n_pos + n_neg + n_ign
        print(f"{split}: {len(names)} images, {total} proposals")
        print(f"  pothole    {n_pos:8d} ({100 * n_pos / total:.2f}%)")
        print(f"  background {n_neg:8d} ({100 * n_neg / total:.2f}%)")
        print(f"  ignored    {n_ign:8d} ({100 * n_ign / total:.2f}%)")
        print(f"  GT potholes with a positive proposal: {n_gt_covered}/{n_gt} "
              f"(recall {n_gt_covered / n_gt:.3f})")

    pickle.dump(out, open("labels.pkl", "wb"))
    print("saved labels.pkl with", len(out), "images")
