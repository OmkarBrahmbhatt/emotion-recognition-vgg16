"""
Real-time emotion recognition web app.

Streams webcam video through Flask, detects faces with OpenCV's Haar cascade,
and labels each face with one of 7 emotions predicted by a VGG-16 model
fine-tuned on FER-2013.

Configuration (environment variables):
    MODEL_PATH    path to the trained model   (default: model.h5)
    CAMERA_INDEX  which webcam to open         (default: 0, the built-in camera)
    PORT          port for the web server      (default: 5001)
"""

import os
import threading

import cv2
import numpy as np
from flask import Flask, Response, render_template
from tensorflow.keras.models import load_model  # type: ignore

MODEL_PATH = os.environ.get("MODEL_PATH", "model.h5")
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
PORT = int(os.environ.get("PORT", "5001"))

# Same order as the model's outputs (alphabetical folder order used in training)
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
INPUT_SIZE = (48, 48)

if not os.path.exists(MODEL_PATH):
    raise SystemExit(
        f"Model file '{MODEL_PATH}' not found. Train one with training.ipynb, "
        "or set MODEL_PATH to your trained model. See README.md."
    )

# compile=False: the model is only used for inference, so training-time
# metrics don't need to be restored
classifier = load_model(MODEL_PATH, compile=False)

# OpenCV's bundled frontal-face detector, loaded once at startup
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

app = Flask(__name__)

_camera = None
_camera_lock = threading.Lock()


def get_camera():
    """Open the webcam on first use and reuse it afterwards."""
    global _camera
    if _camera is None:
        _camera = cv2.VideoCapture(CAMERA_INDEX)
        if not _camera.isOpened():
            _camera = None
            raise RuntimeError(f"Could not open camera {CAMERA_INDEX}. Try CAMERA_INDEX=1.")
    return _camera


def preprocess_face(gray, box):
    """Crop a face and prepare it exactly like the training images:
    grayscale -> 48x48 -> 3 channels -> scaled to [0, 1]."""
    x, y, w, h = box
    face = cv2.resize(gray[y:y + h, x:x + w], INPUT_SIZE, interpolation=cv2.INTER_AREA)
    face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)
    return face.astype("float32") / 255.0


def detect_emotion(frame):
    """Find faces in a frame, predict each one's emotion, and draw the result."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        return frame

    # Predict all faces in one batch; calling the model directly is much
    # faster than model.predict() for small inputs
    batch = np.stack([preprocess_face(gray, box) for box in faces])
    probabilities = classifier(batch, training=False).numpy()

    for (x, y, w, h), probs in zip(faces, probabilities):
        best = int(np.argmax(probs))
        label = f"{EMOTIONS[best]} {probs[best]:.0%}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    return frame


def generate_frames():
    """Yield annotated webcam frames as an MJPEG stream for the browser."""
    camera = get_camera()
    while True:
        with _camera_lock:
            success, frame = camera.read()
        if not success:
            break
        frame = detect_emotion(frame)
        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")


@app.route("/")
def index():
    """Serve the page that displays the video feed."""
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    """Stream the live, emotion-annotated video."""
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    try:
        app.run(host="127.0.0.1", port=PORT, threaded=True)
    finally:
        if _camera is not None:
            _camera.release()
