import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical

# LOAD
X = np.load("encoded_features.npy")
y = np.load("labels.npy")

X = X.reshape(-1, 5, 5, 1)

y_cat = to_categorical(y, num_classes=5)

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_cat,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# MODEL
model = load_model("cnn_model.keras")

# PREDICT
y_pred = model.predict(X_test)

y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

# METRICS
acc = accuracy_score(y_true, y_pred_classes)

print("\nAccuracy:", acc)

print("\nClassification Report:\n")

print(
    classification_report(
        y_true,
        y_pred_classes
    )
)

print("\nConfusion Matrix:\n")

print(
    confusion_matrix(
        y_true,
        y_pred_classes
    )
)