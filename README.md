# Real-Time Facial Emotion Recognition (VGG-16 + FER-2013)

A web app that reads your webcam, finds faces, and labels each one with one of seven emotions: **Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise**.

This project was built by me during my internship.

## How it works

```
webcam frame → grayscale → Haar cascade face detection → crop each face
            → resize to 48×48 → VGG-16 classifier → label + confidence drawn on the video
```

- **Model:** VGG-16 pre-trained on ImageNet, with its first 11 layers frozen and a new head (batch norm, Gaussian noise, global average pooling, Dense 256 → 128 → 7) fine-tuned on FER-2013.
- **Training:** data augmentation (rotation, shifts, zoom, horizontal flips), class weights to offset class imbalance, early stopping, and learning-rate reduction on plateau.
- **App:** Flask streams the annotated video to the browser as MJPEG. All faces in a frame are classified in one batch.

## Dataset

[FER-2013](https://www.kaggle.com/datasets/msambare/fer2013): 35,888 grayscale 48×48 face images.

| | Angry | Disgust | Fear | Happy | Neutral | Sad | Surprise | Total |
|---|---|---|---|---|---|---|---|---|
| Train | 3,995 | 436 | 4,097 | 7,215 | 4,965 | 4,830 | 3,171 | 28,709 |
| Test | 959 | 111 | 1,024 | 1,774 | 1,233 | 1,247 | 831 | 7,179 |

"Disgust" has 16× fewer training images than "Happy", which is why training uses class weights.

## Results

Evaluated with `evaluate.py` on the full FER-2013 test set (7,178 images) using the [v1.0 model](https://github.com/OmkarBrahmbhatt/emotion-recognition-vgg16/releases/tag/v1.0):

| | Value |
|---|---|
| **Accuracy (7 classes)** | **64.6%** |
| Macro F1 | 0.639 |
| Weighted F1 | 0.644 |

| Emotion | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Angry | 0.567 | 0.572 | 0.569 | 958 |
| Disgust | 0.701 | 0.676 | 0.688 | 111 |
| Fear | 0.526 | 0.465 | 0.494 | 1,024 |
| Happy | 0.859 | 0.811 | 0.834 | 1,774 |
| Neutral | 0.565 | 0.655 | 0.607 | 1,233 |
| Sad | 0.521 | 0.481 | 0.500 | 1,247 |
| Surprise | 0.731 | 0.829 | 0.777 | 831 |

![Confusion matrix on the FER-2013 test set](results/confusion_matrix.png)

**What the confusion matrix shows**

- **Happy (81%) and Surprise (83%)** are recognized most reliably; both have distinctive mouth shapes.
- **Fear (46%) and Sad (48%)** are the hardest. Sad is mistaken for Neutral 20% of the time, and Fear for Sad 18% of the time.
- **Disgust** scores well (68%) despite having only 436 training images, which suggests the class weights worked. Its main error is being labelled Angry (20%).

For context, human accuracy on FER-2013 is estimated at about 65%, and strong published models reach roughly 70–73%.

**Caveat:** the v1.0 model was trained before the fixes below, when the test set was also used for early stopping. That can make 64.6% slightly optimistic. Re-training with the corrected `training.ipynb` would give a fully clean number.

The first version of this project reported **94% training and 90% test accuracy**. Those numbers came from the wrong metric (see below).

To reproduce:

```bash
python evaluate.py --model model.h5 --test-dir dataset/test
```

## What I got wrong the first time, and fixed

I revisited this project a year after building it. The main problems I found:

1. **Wrong accuracy metric.** Training used `BinaryAccuracy`, which scores each of the 7 outputs as a separate yes/no question. A model that always predicts "none of them" already scores 6/7 ≈ 86% on that metric, so the reported 90% was close to meaningless. Training now uses `CategoricalAccuracy`, which measures how often the top prediction is the right emotion.
2. **Fake confusion matrix.** The notebook plotted a hard-coded 3×3 example matrix ("Class A/B/C") rather than the model's results. It now plots the real 7×7 matrix and prints a per-class report.
3. **Predictions misaligned with labels.** The test set was loaded with `shuffle=True`, so the predictions didn't line up with the true labels. It now uses `shuffle=False`.
4. **Test set used for validation.** The test set controlled early stopping and the learning-rate schedule, so it wasn't truly unseen. A validation split is now taken from the training data instead.
5. **Last epoch saved, not the best one.** The checkpoint now uses `save_best_only=True`, and early stopping restores the best weights.
6. **App issues.** It reloaded the face detector on every frame, called `model.predict` once per face (slow), defaulted to a secondary camera, and ran in debug mode. All fixed.
7. **Repo hygiene.** I removed duplicate and broken notebooks and hard-coded Windows paths, and added `requirements.txt` and `.gitignore`.

## Run it

**1. Install**

```bash
git clone https://github.com/OmkarBrahmbhatt/emotion-recognition-vgg16.git
cd emotion-recognition-vgg16
pip install -r requirements.txt
```

**2. Get the trained model**

Download `model.h5` (165 MB) from the [v1.0 release](https://github.com/OmkarBrahmbhatt/emotion-recognition-vgg16/releases/tag/v1.0) into the project folder:

```bash
curl -L -o model.h5 https://github.com/OmkarBrahmbhatt/emotion-recognition-vgg16/releases/download/v1.0/model.h5
```

To train your own instead, download FER-2013 into `dataset/train/<emotion>/` and `dataset/test/<emotion>/`, then run `training.ipynb`. It saves the best model to `model.h5`.

**3. Start the app**

```bash
python app.py
```

Open http://127.0.0.1:5001 and allow camera access.

| Environment variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `model.h5` | trained model file |
| `CAMERA_INDEX` | `0` | webcam to use (try `1` for an external camera) |
| `PORT` | `5001` | web server port |
| `FER_DATA_DIR` | `dataset` | dataset location used by `training.ipynb` |

## Project structure

```
app.py              Flask app: webcam → face detection → emotion → video stream
evaluate.py         Test-set accuracy, per-class report, confusion matrix
results/            Metrics and confusion matrix for the v1.0 model
training.ipynb      Data exploration, VGG-16 fine-tuning, evaluation
templates/          Web page that shows the video stream
requirements.txt
```

## Limitations and next steps

- FER-2013 images are small, low-resolution, and have noisy labels; human accuracy on it is estimated at only about 65%.
- The Haar cascade only finds roughly frontal faces and struggles with poor lighting.
- Emotion recognition models can perform unevenly across ages, skin tones, and cultures. This model hasn't been audited for that.
- Next: re-train with the corrected pipeline for a fully clean test score, replace the Haar cascade with a modern face detector, and add a short demo GIF.

## License

[MIT](LICENSE)
