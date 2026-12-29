import pickle

import cv2
import mediapipe as mp

from src.config import DATASET_PATH, MIN_DETECTION_CONFIDENCE, RAW_DATA_DIR


def extract_dataset() -> None:
    """Extract normalized 21-point MediaPipe hand landmarks from raw images and save dataset.pickle."""
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(
            f"Raw image directory not found at {RAW_DATA_DIR}. Run `python -m src.collect_images` first."
        )

    mp_hands = mp.solutions.hands
    data = []
    labels = []

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
    ) as hands:
        for class_dir in sorted(RAW_DATA_DIR.iterdir()):
            if not class_dir.is_dir():
                continue

            for img_path in sorted(class_dir.iterdir()):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                results = hands.process(img_rgb)

                if not results.multi_hand_landmarks:
                    continue

                hand_landmarks = results.multi_hand_landmarks[0]
                xs = [lm.x for lm in hand_landmarks.landmark]
                ys = [lm.y for lm in hand_landmarks.landmark]
                min_x, min_y = min(xs), min(ys)

                features = []
                for lm in hand_landmarks.landmark:
                    features.append(lm.x - min_x)
                    features.append(lm.y - min_y)

                data.append(features)
                labels.append(class_dir.name)

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DATASET_PATH, "wb") as f:
        pickle.dump({"data": data, "labels": labels}, f)

    print(f"Saved {len(data)} hand landmark samples to {DATASET_PATH}")


if __name__ == "__main__":
    extract_dataset()
