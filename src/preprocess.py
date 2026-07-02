import numpy as np
from sklearn.preprocessing import MinMaxScaler
import pickle
from scipy.ndimage import zoom

def resize_to_match(data, target_rows, target_cols):
    resized = []
    for i in range(len(data)):
        # Fill nan before zoom
        frame = data[i].copy()
        frame = np.where(np.isnan(frame), 
                        np.nanmean(frame) if not np.all(np.isnan(frame)) else 25.0,
                        frame)
        factor_r = target_rows / data.shape[1]
        factor_c = target_cols / data.shape[2]
        zoomed = zoom(frame, (factor_r, factor_c))
        # Fill any nan created by zoom
        zoomed = np.nan_to_num(zoomed, nan=25.0)
        resized.append(zoomed)
    return np.array(resized)

def normalize_data(data):
    original_shape = data.shape
    data_2d = data.reshape(-1, 1)
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data_2d)
    data_scaled = data_scaled.reshape(original_shape)
    return data_scaled, scaler

def create_sequences(data, seq_len=7):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)

def save_scaler(scaler, path):
    with open(path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved to {path}")

def load_scaler(path):
    with open(path, 'rb') as f:
        scaler = pickle.load(f)
    return scaler

def split_data(X, y, train=0.6, val=0.2):
    n = len(X)
    train_end = int(n * train)
    val_end = int(n * (train + val))
    X_train = X[:train_end]
    y_train = y[:train_end]
    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]
    X_test = X[val_end:]
    y_test = y[val_end:]
    print(f"Train: {X_train.shape}")
    print(f"Val:   {X_val.shape}")
    print(f"Test:  {X_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test

if __name__ == "__main__":
    from data_loader import load_all_years

    # Load all 3 datasets
    rainfall = load_all_years("data/raw/rainfall", "rainfall")
    maxtemp  = load_all_years("data/raw/maxtemp", "temp")
    mintemp  = load_all_years("data/raw/mintemp", "temp")

    # Target size = rainfall grid size
    TARGET_ROWS = rainfall.shape[1]  # 19
    TARGET_COLS = rainfall.shape[2]  # 12

    # Resize temp to match rainfall grid
    print("Resizing temperature grids...")
    maxtemp_r = resize_to_match(maxtemp, TARGET_ROWS, TARGET_COLS)
    mintemp_r = resize_to_match(mintemp, TARGET_ROWS, TARGET_COLS)
    print(f"MaxTemp resized: {maxtemp_r.shape}")
    print(f"MinTemp resized: {mintemp_r.shape}")

    # Fill missing values

    rainfall  = np.nan_to_num(rainfall, nan=0.0)
    maxtemp_r = np.where(
        np.isnan(maxtemp_r),
        np.nanmean(maxtemp_r),
        maxtemp_r
)
    mintemp_r = np.where(
        np.isnan(mintemp_r),
        np.nanmean(mintemp_r),
        mintemp_r
)


    # Normalize each
    rainfall_s,  s1 = normalize_data(rainfall)
    maxtemp_s,   s2 = normalize_data(maxtemp_r)
    mintemp_s,   s3 = normalize_data(mintemp_r)

    # Save scalers
    save_scaler(s1, "data/processed/scaler_rainfall.pkl")
    save_scaler(s2, "data/processed/scaler_maxtemp.pkl")
    save_scaler(s3, "data/processed/scaler_mintemp.pkl")
    print("Scalers saved ✅")

    # Stack as channels → (days, rows, cols, 3)
    combined = np.stack([rainfall_s, maxtemp_s, mintemp_s], axis=-1)
    print("Combined shape:", combined.shape)

    # Create sequences
    X, y = create_sequences(combined, seq_len=15)
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    # Split
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y)
    # Save processed data
    import os
    os.makedirs("data/processed", exist_ok=True)
    np.save("data/processed/X_train.npy", X_train)
    np.save("data/processed/y_train.npy", y_train)
    np.save("data/processed/X_val.npy",   X_val)
    np.save("data/processed/y_val.npy",   y_val)
    np.save("data/processed/X_test.npy",  X_test)
    np.save("data/processed/y_test.npy",  y_test)
    print("All data saved to data/processed/ ✅")