import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.config import DATASET_PATH, MODEL_PATH


def train_classifier() -> None:
    """Train a RandomForestClassifier on extracted hand landmarks and persist the model."""
    with open(DATASET_PATH, "rb") as f:
        data_dict = pickle.load(f)

    data = np.asarray(data_dict["data"])
    labels = np.asarray(data_dict["labels"])

    x_train, x_test, y_train, y_test = train_test_split(
        data,
        labels,
        test_size=0.2,
        shuffle=True,
        stratify=labels,
        random_state=42,
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Validation Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, y_pred))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model}, f)

    print(f"Saved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    train_classifier()
