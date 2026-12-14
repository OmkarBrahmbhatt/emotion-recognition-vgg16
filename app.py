"""
Real-time emotion detection web app.

Streams webcam video through Flask, detects faces with a Haar cascade,
and labels each face with one of 7 emotions predicted by a VGG-16 model
trained on the FER-2013 dataset.
"""

from flask import Flask, render_template, Response
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model # type: ignore

app = Flask(__name__)

# Trained emotion classifier (expects 48x48 RGB images scaled to [0, 1])
classifier = load_model("model.h5")

# Output classes, in the same order as the model's prediction vector
emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# OpenCV's built-in frontal-face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Camera index 1 = external webcam; change to 0 for the built-in camera
camera = cv2.VideoCapture(1)

def detect_emotion(frame):
    """Find faces in a frame, predict each one's emotion, and draw the result."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        # Crop the face and preprocess it to match the model's training input
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (48, 48))
        roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
        roi = np.expand_dims(roi, axis=0)
        roi = roi.astype("float32") / 255.0

        # Pick the emotion with the highest predicted probability
        prediction = classifier.predict(roi)[0]
        emotion = emotion_labels[np.argmax(prediction)]

        # Draw a box around the face and write the emotion above it
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    return frame


def generate_frames():
    """Yield annotated webcam frames as an MJPEG stream for the browser."""
    while True:
        success, frame = camera.read()
        if not success:
            break
        frame = detect_emotion(frame)
        _, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")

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
        app.run(debug=True, port=5001)
    except KeyboardInterrupt:
        print("Shutting down...")
    finally:
        # Release any OpenCV windows on exit
        cv2.destroyAllWindows()
        cv2.waitKey(1)
