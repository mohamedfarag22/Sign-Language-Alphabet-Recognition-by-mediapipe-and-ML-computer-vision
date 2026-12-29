import cv2

from src.config import CAMERA_INDEX, DATASET_SIZE, LABELS_DICT, NUM_CLASSES, RAW_DATA_DIR


def collect_images() -> None:
    """Capture webcam images for each sign language class into data/raw/<class_id>."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at camera index {CAMERA_INDEX}.")

    try:
        for class_id in range(NUM_CLASSES):
            class_dir = RAW_DATA_DIR / str(class_id)
            class_dir.mkdir(parents=True, exist_ok=True)
            label = LABELS_DICT.get(class_id, str(class_id))
            print(f"Collecting data for class {class_id} ({label})")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                cv2.putText(
                    frame,
                    f'Class {label} - Press "Q" to start',
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.imshow("Collect Images", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            counter = 0
            while counter < DATASET_SIZE:
                ret, frame = cap.read()
                if not ret:
                    break
                cv2.imshow("Collect Images", frame)
                cv2.waitKey(1)
                cv2.imwrite(str(class_dir / f"{counter}.jpg"), frame)
                counter += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    collect_images()
