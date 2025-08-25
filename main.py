import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "free-spoken-digit-dataset-master", "recordings")

# Step 1: Extract features
def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)
    # Fix for n_fft warning
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=1024)
    return np.mean(mfcc.T, axis=0)  # average across time

# Load all audio files and extract features
X, y = [], []
for file_name in os.listdir(DATA_PATH):
    if file_name.endswith(".wav"):
        label = file_name.split("_")[0]  # digit comes before "_"
        file_path = os.path.join(DATA_PATH, file_name)
        features = extract_features(file_path)
        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Feature matrix shape:", X.shape)
print("Labels shape:", y.shape)
print("Example feature vector:", X[0])

# Save features and labels
np.savez("features_labels.npz", X=X, y=y)
print("Features and labels saved to features_labels.npz")

# Step 2 + 3: Split dataset and train classifier
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Model accuracy on test set:", acc)

# Save trained model
joblib.dump(clf, "digit_classifier.joblib")
print("Trained model saved as digit_classifier.joblib")



