import numpy as np
import os

# IMD Grid dimensions
RAINFALL_ROWS = 135
RAINFALL_COLS = 129
TEMP_ROWS = 31
TEMP_COLS = 31

# Full India lat/lon grid
RAINFALL_LAT = np.linspace(6.5, 38.5, RAINFALL_ROWS)
RAINFALL_LON = np.linspace(66.5, 100.0, RAINFALL_COLS)
TEMP_LAT = np.linspace(7.5, 37.5, TEMP_ROWS)
TEMP_LON = np.linspace(67.5, 97.5, TEMP_COLS)

# Kerala bounding box
LAT_MIN, LAT_MAX = 8.0, 12.5
LON_MIN, LON_MAX = 74.5, 77.5

def read_rainfall(filepath):
    data = np.fromfile(filepath, dtype='float32')
    days = len(data) // (RAINFALL_ROWS * RAINFALL_COLS)
    grid = data.reshape((days, RAINFALL_ROWS, RAINFALL_COLS))
    grid[grid <= -999] = np.nan
    return grid

def read_temperature(filepath):
    data = np.fromfile(filepath, dtype='float32')
    days = len(data) // (TEMP_ROWS * TEMP_COLS)
    grid = data.reshape((days, TEMP_ROWS, TEMP_COLS))
    grid[grid >= 99.9] = np.nan
    return grid

def clip_to_kerala(grid, lat, lon):
    lat_idx = np.where((lat >= LAT_MIN) & (lat <= LAT_MAX))[0]
    lon_idx = np.where((lon >= LON_MIN) & (lon <= LON_MAX))[0]
    return grid[:, lat_idx[0]:lat_idx[-1]+1, lon_idx[0]:lon_idx[-1]+1]

def load_all_years(folder, data_type='rainfall'):
    all_data = []
    files = sorted(
        [f for f in os.listdir(folder)
         if f.lower().endswith(".grd")]
    )
    for f in files:
        filepath = os.path.join(folder, f)
        if data_type == 'rainfall':
            grid = read_rainfall(filepath)
            kerala = clip_to_kerala(grid, RAINFALL_LAT, RAINFALL_LON)
        else:
            grid = read_temperature(filepath)
            kerala = clip_to_kerala(grid, TEMP_LAT, TEMP_LON)
        all_data.append(kerala)
        print(f"Loaded {f} → shape: {kerala.shape}")
    return np.concatenate(all_data, axis=0)

if __name__ == "__main__":
    rainfall = load_all_years(
        "data/raw/rainfall",
        "rainfall"
    )
    print("Rainfall shape:", rainfall.shape)
    maxtemp = load_all_years(
        "data/raw/maxtemp",
        "temp"
    )
    print("Max temp shape:", maxtemp.shape)
    mintemp = load_all_years(
        "data/raw/mintemp",
        "temp"
    )
    print("Min temp shape:", mintemp.shape)