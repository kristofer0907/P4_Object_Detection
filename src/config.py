"""Central configuration defaults for IDLCV Project 4 (Pothole Detection)."""

from pathlib import Path

# Default dataset path on DTU HPC
DEFAULT_DATA_DIR = Path("/dtu/datasets1/02516/potholes")
DEFAULT_RESULTS_DIR = Path("results")

# Deterministic seed & train/val split
DEFAULT_SEED = 42
DEFAULT_VAL_RATIO = 0.2

# Part 4.1: Selective Search & proposal labeling
DEFAULT_SS_MODE = "fast"            # "fast" or "quality"
DEFAULT_SS_MAX_DIM = 500            # Resize longest side before SS for speed
DEFAULT_MIN_BOX_SIZE = 10           # Drop proposals smaller than 10px in orig coords
DEFAULT_MAX_PROPOSALS = 2000        # Max proposals cached per image
DEFAULT_NUM_PROPOSALS = 1000        # Default top-K used for training/testing
DEFAULT_POS_IOU_THRESH = 0.5        # IoU >= 0.5 -> pothole (label 1)
DEFAULT_NEG_IOU_LOW = 0.0           # Lower bound for background proposals
DEFAULT_NEG_IOU_HIGH = 0.3          # IoU < 0.3 -> background (label 0); [0.3, 0.5) ignored
EVAL_K_VALUES = [50, 100, 200, 300, 500, 750, 1000, 1500, 2000]
EVAL_IOU_THRESHOLDS = [0.5, 0.7]

# Part 4.2: Proposal classifier (R-CNN CNN)
DEFAULT_BACKBONE = "resnet18"
DEFAULT_IMAGE_SIZE = 224
DEFAULT_CONTEXT_PAD = 16            # R-CNN style context padding (pixels in warped 224px space)
DEFAULT_BATCH_SIZE = 64
DEFAULT_POS_FRACTION = 0.25         # 25% positive, 75% negative per minibatch (Girshick et al.)
DEFAULT_EPOCHS = 15
DEFAULT_LR_HEAD = 1e-3
DEFAULT_LR_BACKBONE = 1e-4
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_FREEZE_EPOCHS = 2

# Part 4.3: Inference, NMS, and AP evaluation
DEFAULT_NMS_IOU_THRESH = 0.3
DEFAULT_AP_SCORE_THRESH = 0.05      # Keep low-confidence boxes before NMS for full PR curve
DEFAULT_VIS_SCORE_THRESH = 0.5      # Threshold used for visual examples & summary counts
DEFAULT_EVAL_IOU_THRESH = 0.5       # Standard Pascal VOC AP@0.5

# Class names (N + 1 classes: background + pothole)
CLASS_NAMES = ["background", "pothole"]
NUM_CLASSES = len(CLASS_NAMES)

# ImageNet normalization
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
