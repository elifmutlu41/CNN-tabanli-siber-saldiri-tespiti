import numpy as np

from sklearn.model_selection import train_test_split

from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Input,
    Conv2D,
    Flatten,
    Dense,
    Dropout
)

from tensorflow.keras.optimizers import Adam

# =========================
# LOAD DATA
# =========================

X = np.load("encoded_features.npy")

y = np.load("labels.npy")

print("Encoded Shape:", X.shape)

# =========================
# RESHAPE -> 5x5 IMAGE
# =========================

X = X.reshape(-1, 5, 5, 1)

print("CNN Input Shape:", X.shape)

# =========================
# ONE HOT
# =========================

y = to_categorical(y, num_classes=5)

# =========================
# SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=np.argmax(y, axis=1)
)

# =========================
# MODEL
# =========================

model = Sequential([

    Input(shape=(5,5,1)),

    Conv2D(
        16,
        (2,2),
        activation='relu',
        padding='same'
    ),

    Conv2D(
        32,
        (2,2),
        activation='relu',
        padding='same'
    ),

    Flatten(),

    Dense(64, activation='relu'),

    Dropout(0.2),

    Dense(5, activation='softmax')
])

# =========================
# COMPILE
# =========================

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================
# TRAIN
# =========================

print("\nCNN eğitiliyor...\n")

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=64,
    validation_split=0.2,
    verbose=1
)

# =========================
# SAVE
# =========================

model.save("cnn_model.keras")

print("\nModel kaydedildi.")