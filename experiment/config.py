from pathlib import Path

# -----------------------
# Training parameters
# -----------------------
IMG_SIZE = 256
BATCH_SIZE = 2
EPOCHS = 300
LR = 1e-3

# -----------------------
# Base project directory
# -----------------------
PROJECT_ROOT = Path(__file__).resolve().parent

# -----------------------
# Dataset paths
# -----------------------
DATASET_ROOT = Path(
    r"C:\Users\USER\Projects\Technyder\marble-defect\dataset"
)

TRAIN_IMAGE_DIR = DATASET_ROOT / "train/images"
TRAIN_MASK_DIR = DATASET_ROOT / "train/masks"

TEST_IMAGE_DIR = DATASET_ROOT / "test/images"
TEST_MASK_DIR = DATASET_ROOT / "test/masks"

# -----------------------
# Experiments directory
# -----------------------
BASE_EXP_DIR = PROJECT_ROOT / "experiments"

# -----------------------
# Device
# -----------------------
DEVICE =  "cpu"
