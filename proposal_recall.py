import pickle, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import get_splits, load_annotation, iou_many

props = pickle.load(open("proposals.pkl", "rb"))
train, _, _ = get_splits()
Ns = [50, 100, 200, 500, 1000, 1500, 2000]

recall, mabo = [], []
for N in Ns:
    best = []                                  # one best IoU per GT pothole
    for xml in train:
        fn, gts = load_annotation(xml)
        P = props[fn][:N]
        for g in gts:
            best.append(iou_many(g, P).max())
    best = np.array(best)
    recall.append((best >= 0.5).mean())
    mabo.append(best.mean())
    print(f"N={N:5d}  recall@0.5={recall[-1]:.3f}  MABO={mabo[-1]:.3f}")

plt.plot(Ns, recall, "o-", label="Recall (IoU ≥ 0.5)")
plt.plot(Ns, mabo, "s-", label="MABO")
plt.xlabel("Proposals per image (N)"); plt.ylabel("Score")
plt.title("Selective Search proposals, training set")
plt.legend(); plt.grid(alpha=.3)
plt.savefig("proposal_recall.png", dpi=150)
