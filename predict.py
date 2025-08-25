import librosa
import numpy as np
import joblib
import os

clf = joblib.load("digit_classifier.joblib")

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)

DEMO_PATH = "data/demo_clips"

for file_name in os.listdir(DEMO_PATH):
    if file_name.endswith(".wav"):
        file_path = os.path.join(DEMO_PATH, file_name)
        features = extract_features(file_path).reshape(1, -1)
        pred = clf.predict(features)[0]
        print(f"{file_name} → Predicted digit: {pred}")

