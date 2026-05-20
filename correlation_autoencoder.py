import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam

# VERİYİ OKU
df = pd.read_csv("balanced_iot_dataset.csv")

# LABEL AYIR
y = df["label"]

X = df.drop(columns=["label"])

# SAYISAL OLMAYANLARI KALDIR
X = X.select_dtypes(include=[np.number])

print("\nİlk feature sayısı:", X.shape[1])

# CORRELATION THRESHOLD
corr_matrix = X.corr().abs()

upper = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

to_drop = [
    column
    for column in upper.columns
    if any(upper[column] > 0.99)
]

X = X.drop(columns=to_drop)

print("Kalan feature sayısı:", X.shape[1])

# INFINITY TEMİZLE
X = X.replace([np.inf, -np.inf], np.nan)

# NaN SATIRLARI SİL
X = X.dropna()

# LABEL'I EŞLE
y = y.loc[X.index]

print("\nTemizlik sonrası shape:", X.shape)

# SCALE
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# TRAIN TEST
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# AUTOENCODER
input_dim = X_train.shape[1]

encoding_dim = 25

input_layer = Input(shape=(input_dim,))

encoded = Dense(64, activation='relu')(input_layer)
encoded = Dense(32, activation='relu')(encoded)
encoded_output = Dense(encoding_dim, activation='relu')(encoded)

decoded = Dense(32, activation='relu')(encoded_output)
decoded = Dense(64, activation='relu')(decoded)
decoded_output = Dense(input_dim, activation='sigmoid')(decoded)

autoencoder = Model(input_layer, decoded_output)

encoder = Model(input_layer, encoded_output)

autoencoder.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='mse'
)

print("\nAutoencoder eğitiliyor...")

autoencoder.fit(
    X_train,
    X_train,
    epochs=50,
    batch_size=128,
    validation_split=0.2,
    verbose=1
)

# LATENT FEATURES
X_encoded = encoder.predict(X_scaled)

print("\nEncoded shape:", X_encoded.shape)

# KAYDET
np.save("encoded_features.npy", X_encoded)
np.save("labels.npy", y.values)

print("\nEncoded featurelar kaydedildi.")