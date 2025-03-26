Emotion Detection System Using VGG-16
This project is a real-time emotion detection system that utilizes a pre-trained VGG-16 model on the FER-2013 dataset for classifying emotions from facial expressions. The system captures video from your webcam, detects faces, and predicts the emotion displayed on the face in real-time.


This system uses a webcam to detect human faces and classify emotions such as:

Angry
Disgust
Fear
Happy
Neutral
Sad
Surprise
The emotion classification is performed by a deep learning model trained using the FER-2013 dataset, which contains grayscale images of size 48x48. The system integrates Haar Cascades for face detection and utilizes the trained model to predict emotions based on the detected faces.

Requirements
Before running the project, make sure to install the necessary Python libraries. You can install them via pip:

bash
Copy
pip install tensorflow keras opencv-python numpy
Dataset
The model was trained on the FER-2013 dataset, which contains over 35,000 labeled grayscale images of human faces, each of size 48x48 pixels. These images are categorized into 7 emotion classes:

Angry
Disgust
Fear
Happy
Neutral
Sad
Surprise
You can find the dataset here: FER-2013 Dataset.

Model
The model is built using a VGG-16 architecture, which is known for its efficiency in extracting features from images. The model is trained to predict one of the 7 emotions based on the facial features. After training the model on the FER-2013 dataset, the accuracy was evaluated to be around:

Training Accuracy: 94%
Testing Accuracy: 90%
The trained model is saved as a .keras file and is loaded into the application to make real-time predictions.

How to Run
Clone the repository or download the code to your local machine.

Ensure that you have the following files:

haarcascade_frontalface_default.xml: This file is the Haar Cascade classifier used for detecting faces.
model.keras: The trained emotion detection model file.
Run the following command to start the webcam and emotion detection system:

bash
Copy
python real_time.py
Replace real_time.py with the name of your Python script, if necessary.

The webcam will open, and faces will be detected and analyzed for emotions in real-time. The predicted emotion will be displayed above the detected face.

To exit the program, press q while the OpenCV window is focused.

Code Explanation
Libraries
cv2 (OpenCV): Used for face detection and image manipulation.
keras: Used to load the pre-trained emotion detection model and perform predictions.
numpy: Used for data manipulation and matrix operations.
Main Process
Face Detection: Using Haar Cascade classifier (haarcascade_frontalface_default.xml), the system detects faces in the live video feed from the webcam.
Preprocessing: Once a face is detected, the region of interest (ROI) is cropped, resized to 48x48, and normalized.
Emotion Prediction: The preprocessed face image is fed into the pre-trained VGG-16 model to predict the emotion.
Display Results: The predicted emotion is displayed on the frame above the face detected.
Key Code Snippets




Acknowledgments
FER-2013 Dataset: The FER-2013 dataset was used for training the emotion detection model.
Haar Cascades: OpenCV's Haar Cascade classifier was used for face detection.
VGG-16 Architecture: The model leverages the VGG-16 architecture for feature extraction and classification.
License
This project is open-source and available under the MIT License. See the LICENSE file for more details.
