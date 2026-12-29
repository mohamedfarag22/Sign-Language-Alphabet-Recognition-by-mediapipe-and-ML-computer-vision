from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DATASET_PATH = DATA_DIR / "dataset.pickle"
MODEL_PATH = PROJECT_ROOT / "models" / "model.p"

LABELS_DICT = {0: "A", 1: "B", 2: "C", 3: "D"}
NUM_CLASSES = len(LABELS_DICT)
DATASET_SIZE = 100

CAMERA_INDEX = 0
MIN_DETECTION_CONFIDENCE = 0.4
INFERENCE_DETECTION_CONFIDENCE = 0.3
