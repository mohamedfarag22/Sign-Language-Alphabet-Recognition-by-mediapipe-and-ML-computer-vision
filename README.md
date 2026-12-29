# Sign Language Alphabet Recognition (MediaPipe & Machine Learning)

Real-time American Sign Language (ASL) alphabet recognition powered by **MediaPipe Hand Landmarker**, **OpenCV**, and a **Scikit-learn Random Forest** classifier. Instead of training on raw pixels, the pipeline extracts 21 normalized 2D hand landmarks (42 translation-invariant features), enabling fast training and low-latency webcam inference.

---

## How It Works

```mermaid
flowchart LR
    A[Webcam / Images] --> B[MediaPipe Hand Landmarker<br/>21 Keypoints]
    B --> C[Relative Normalization<br/>42 Features]
    C --> D[RandomForestClassifier]
    D --> E[Real-Time Prediction Overlay]
```

1. **Image Capture (`src/collect_images.py`):** Records labeled webcam frames for each target sign class (`A`, `B`, `C`, `D` by default).
2. **Landmark Extraction (`src/create_dataset.py`):** Uses MediaPipe Hands to extract 21 `(x, y)` landmarks per frame, normalized relative to the hand's bounding origin `(min_x, min_y)`, and saves them to `data/dataset.pickle`.
3. **Model Training (`src/train_classifier.py`):** Splits the landmark dataset with stratification (80/20), trains a `RandomForestClassifier`, reports validation accuracy and classification metrics, and saves the model to `models/model.p`.
4. **Live Inference (`src/inference.py`):** Tracks a hand in real time from the webcam, draws landmarks and a bounding box, and overlays the predicted sign letter.

---

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   └── asl_alphabet_reference.png
├── data/
│   └── dataset.pickle          # Pre-extracted landmark features
├── models/
│   └── model.p                 # Pretrained Random Forest classifier
└── src/
    ├── __init__.py
    ├── config.py               # Shared paths, labels, and detection settings
    ├── collect_images.py       # Step 1: Collect webcam samples per class
    ├── create_dataset.py       # Step 2: Extract MediaPipe hand landmarks
    ├── train_classifier.py     # Step 3: Train & evaluate classifier
    └── inference.py            # Step 4: Real-time webcam recognition
```

---

## Quick Start

### 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Real-Time Inference (Using Included Pretrained Model)

```bash
python -m src.inference
```

Press **`Q`** in the video window to exit.

### 3. Train on Your Own Custom Signs (Optional)

Edit `LABELS_DICT` and `DATASET_SIZE` in [`src/config.py`](src/config.py), then run the full pipeline:

```bash
python -m src.collect_images
python -m src.create_dataset
python -m src.train_classifier
python -m src.inference
```

---

## ASL Reference Chart

![ASL Alphabet Reference](assets/asl_alphabet_reference.png)
