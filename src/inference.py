import pickle

import cv2
import mediapipe as mp
import numpy as np

from src.config import (
    CAMERA_INDEX,
    INFERENCE_DETECTION_CONFIDENCE,
    LABELS_DICT,
    MODEL_PATH,
)


def run_inference() -> None:
    """Run real-time webcam Sign Language alphabet recognition using MediaPipe and RandomForest."""
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)["model"]

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at camera index {CAMERA_INDEX}.")

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=INFERENCE_DETECTION_CONFIDENCE,
        ) as hands:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                height, width, _ = frame.shape
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(frame_rgb)

                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    xs = [lm.x for lm in hand_landmarks.landmark]
                    ys = [lm.y for lm in hand_landmarks.landmark]
                    min_x, min_y = min(xs), min(ys)

                    features = []
                    for lm in hand_landmarks.landmark:
                        features.append(lm.x - min_x)
                        features.append(lm.y - min_y)

                    x1 = max(0, int(min_x * width) - 10)
                    y1 = max(0, int(min_y * height) - 10)
                    x2 = min(width, int(max(xs) * width) + 10)
                    y2 = min(height, int(max(ys) * height) + 10)

                    prediction = model.predict([np.asarray(features)])
                    predicted_character = LABELS_DICT.get(int(prediction[0]), str(prediction[0]))

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
                    cv2.putText(
                        frame,
                        predicted_character,
                        (x1, max(30, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.3,
                        (0, 0, 0),
                        3,
                        cv2.LINE_AA,
                    )

                cv2.imshow("Sign Language Recognition (Press Q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_inference()