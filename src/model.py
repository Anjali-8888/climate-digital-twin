import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    ConvLSTM2D, BatchNormalization,
    Conv2D, Input, Dropout
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import numpy as np

def build_model(seq_len=15, rows=19, cols=12, channels=3):
    inputs = Input(shape=(seq_len, rows, cols, channels))

    x = ConvLSTM2D(
        filters=64,
        kernel_size=(3, 3),
        padding='same',
        return_sequences=True,
        activation='tanh'
    )(inputs)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)

    x = ConvLSTM2D(
        filters=32,
        kernel_size=(3, 3),
        padding='same',
        return_sequences=False,
        activation='tanh'
    )(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)

    # tanh output for residual prediction
    outputs = Conv2D(
        filters=channels,
        kernel_size=(1, 1),
        activation='tanh',
        padding='same'
    )(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=0.0005),
        loss=tf.keras.losses.Huber(),
        metrics=['mae']
    )
    return model

if __name__ == "__main__":
    # Load data
    X_train = np.load("data/processed/X_train.npy")
    y_train = np.load("data/processed/y_train.npy")
    X_val   = np.load("data/processed/X_val.npy")
    y_val   = np.load("data/processed/y_val.npy")

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    # Residual prediction targets
    y_train_delta = y_train - X_train[:, -1]
    y_val_delta   = y_val   - X_val[:, -1]
    print("Delta train range:",
          y_train_delta.min(), y_train_delta.max())

    model = build_model()
    model.summary()

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=7,
        restore_best_weights=True
    )

    y_train_delta = y_train - X_train[:, -1]
    y_val_delta   = y_val   - X_val[:, -1]

    history = model.fit(
        X_train,
        y_train_delta,
        validation_data=(X_val, y_val_delta),
        epochs=20,
        batch_size=8,
        callbacks=[early_stop]
    )

    model.save("models/climate_digital_twin.keras")

    plt.switch_backend('Agg')
    plt.plot(history.history["loss"])
    plt.plot(history.history["val_loss"])
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(["Train", "Validation"])
    plt.title("Training Loss — Residual ConvLSTM")
    plt.savefig("models/training_loss.png")
    plt.close()
    print("Model saved ✅")
    print("Loss graph saved ✅")