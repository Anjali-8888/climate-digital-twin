# AI-Powered Digital Twin of India's Climate using India's National Data

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-Deep%20Learning-orange)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)](https://streamlit.io/)
[![Status](https://img.shields.io/badge/Status-ISRO%20Hackathon%20PoC-green)]()

## 1. Project Overview

This project is a Proof-of-Concept AI-powered Digital Twin of India's climate, developed for the ISRO Hackathon. The current implementation focuses on Kerala as the selected pilot region and uses India's national IMD gridded climate datasets to analyze and predict rainfall and temperature.

The system provides a complete climate intelligence workflow:

- Data preprocessing from IMD gridded files
- ConvLSTM-based AI prediction
- Digital twin state simulation
- 7-day climate forecasting
- What-if climate scenario simulation
- Interactive Streamlit dashboard
- Geospatial visualization using Folium
- Model evaluation using RMSE, MAE, and correlation

## 2. Problem Statement

**Problem Statement:** AI-Powered Digital Twin of India's Climate using India's National Data

The challenge is to design a scalable AI-driven climate digital twin using national datasets. The Proof of Concept is expected to focus on key climate variables such as rainfall and temperature, generate high-resolution analyses, provide short-term predictions over a selected pilot region, and include interactive visualization and what-if scenario simulation.

## 3. Objectives

The objectives of this project are:

- Build a Proof-of-Concept climate digital twin for Kerala.
- Use IMD national gridded rainfall and temperature datasets.
- Predict rainfall, maximum temperature, and minimum temperature.
- Generate 7-day short-term climate forecasts.
- Provide an interactive dashboard for visualization.
- Enable what-if simulations for rainfall and temperature changes.
- Evaluate prediction performance using RMSE, MAE, and correlation.
- Provide a scalable framework that can be extended to larger regions in future.

## 4. Features

- IMD gridded rainfall and temperature data loading
- Kerala region clipping from national grids
- Temperature grid resizing to match rainfall grid
- Missing value handling
- Normalization and scaler saving
- 15-day sequence generation
- Residual ConvLSTM prediction model
- 7-day recursive climate forecasting
- What-if rainfall and temperature simulation
- Interactive Streamlit dashboard
- Folium-based geospatial map
- Plotly heatmaps for rainfall and temperature
- Risk indicators for flood, heat stress, and drought
- Model validation against a persistence baseline
- Approximate Monte Carlo Dropout uncertainty estimation

## 5. Project Architecture

```mermaid
flowchart TD
    A[IMD National Climate Datasets] --> B[Data Loader]
    B --> C[Kerala Region Clipping]
    C --> D[Preprocessing Pipeline]
    D --> D1[Missing Value Handling]
    D --> D2[Grid Resizing]
    D --> D3[Normalization]
    D --> D4[15-Day Sequence Creation]
    D4 --> E[Residual ConvLSTM Model]
    E --> F[Climate Digital Twin Engine]
    F --> G[7-Day Forecast]
    F --> H[What-if Scenario Simulation]
    G --> I[Streamlit Dashboard]
    H --> I
    I --> J[Geospatial Map and Climate Visualizations]
    I --> K[Evaluation Metrics]
```

## 6. Technology Stack

| Category | Tools / Libraries |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Model Architecture | ConvLSTM |
| Data Processing | NumPy, SciPy, Pandas |
| Machine Learning Utilities | Scikit-learn |
| Visualization | Plotly, Matplotlib |
| Geospatial Visualization | Folium, streamlit-folium |
| Dashboard | Streamlit |

## 7. Folder Structure

```text
climate-digital-twin/
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ dashboard/
Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ app.py
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ data/
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ raw/
Ã¢â€â€š   Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ rainfall/
Ã¢â€â€š   Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ maxtemp/
Ã¢â€â€š   Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ mintemp/
Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ processed/
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ models/
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ climate_digital_twin.keras
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ climate_digital_twin.h5
Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ training_loss.png
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ src/
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ data_loader.py
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ preprocess.py
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ model.py
Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ twin.py
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ train.py
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ requirements.txt
Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ README.md
```

## 8. Installation

### Python Requirement

Python 3.10 or higher is recommended.

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

On Windows:

```bash
venv\Scripts\activate
```

On Linux/macOS:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not yet populated, install the required packages manually:

```bash
pip install numpy pandas scipy scikit-learn tensorflow matplotlib streamlit plotly folium streamlit-folium
```

## 9. Dataset Information

The project uses IMD national gridded climate datasets.

| Dataset | Variable | Period Used | Notes |
|---|---|---:|---|
| IMD Gridded Rainfall | Rainfall | 2020-2024 | Used as the main rainfall variable |
| IMD Maximum Temperature | Max temperature | 2020-2024 | Resized to match rainfall grid |
| IMD Minimum Temperature | Min temperature | 2020-2024 | Resized to match rainfall grid |

Expected raw data layout:

```text
data/raw/rainfall/Rainfall_2020.grd
data/raw/rainfall/Rainfall_2021.grd
...
data/raw/maxtemp/MaxTemp_2020.GRD
data/raw/maxtemp/MaxTemp_2021.GRD
...
data/raw/mintemp/MinTemp_2020.GRD
data/raw/mintemp/MinTemp_2021.GRD
...
```

Dataset links:

- IMD Gridded Rainfall: https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_Bin.html
- IMD Maximum Temperature: https://imdpune.gov.in/cmpg/Griddata/Max_1_Bin.html
- IMD Minimum Temperature: https://www.imdpune.gov.in/cmpg/Griddata/Min_1_Bin.html

## 10. How to Run the Project

### Run Full Training Pipeline

```bash
python train.py
```

This runs:

1. Data preprocessing
2. Model training
3. Model saving
4. Training loss plot generation

### Run Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in the browser, usually at:

```text
http://localhost:8501
```

## 11. Dashboard Overview

The Streamlit dashboard provides:

- Current climate state over Kerala
- Average rainfall, maximum temperature, and minimum temperature
- Folium geospatial map for the Kerala pilot region
- Rainfall-colored grid points
- Rainfall, max temperature, and min temperature heatmaps
- Model validation table
- 7-day forecast page
- What-if simulation page
- Climate risk indicators
- Scenario difference maps
- Approximate confidence score and uncertainty heatmaps

## 12. AI Model

The AI model is based on ConvLSTM2D, which is suitable for climate data because it learns both spatial and temporal patterns.

The project uses a residual prediction approach:

```text
next_state = current_state + predicted_delta
```

This design is useful because short-term climate variables often have a strong persistence baseline. Instead of predicting the full next state directly, the model learns the correction from the current climate state.

Model inputs:

- 15-day climate sequence
- Rainfall channel
- Maximum temperature channel
- Minimum temperature channel

Model output:

- Predicted residual change for the next climate state

## 13. Digital Twin Workflow

The digital twin workflow is:

1. Load recent climate state sequence.
2. Predict the residual change using the ConvLSTM model.
3. Add the predicted change to the current climate state.
4. Clip predictions to valid normalized range.
5. Update the twin state.
6. Repeat for recursive 7-day forecasting.
7. Visualize predicted climate state and risk indicators.

## 14. What-if Simulation

The what-if simulator allows users to modify climate inputs and observe the model response.

Implemented scenarios:

- Custom rainfall and temperature perturbation
- Flood scenario with increased rainfall
- Heatwave scenario with increased temperature
- Drought scenario with reduced rainfall

The dashboard compares:

- Normal prediction
- Scenario prediction
- Difference maps
- Impact summary metrics
- Risk indicators

## Approximate Uncertainty Estimation

The dashboard includes an optional uncertainty estimation layer using Monte Carlo Dropout during inference only. The existing ConvLSTM model is not retrained or modified.

For uncertainty estimation, the model is evaluated multiple times with dropout active. The dashboard summarizes:

- Mean prediction
- Standard deviation
- Confidence interval
- Approximate confidence score

These values represent approximate model uncertainty based on Monte Carlo Dropout. They are not calibrated meteorological probabilities.

## 15. Evaluation Metrics

The project evaluates prediction quality using:

| Metric | Purpose |
|---|---|
| RMSE | Measures overall prediction error, penalizing larger errors |
| MAE | Measures average absolute prediction error |
| Correlation | Measures similarity between predicted and observed patterns |

The model is also compared with a persistence baseline:

```text
Persistence baseline: tomorrow = today
```

## 16. Results

Current verified normalized test-set performance:

| Metric | Persistence Baseline | Residual ConvLSTM |
|---|---:|---:|
| RMSE | 0.03466 | 0.03463 |
| MAE | 0.02078 | 0.02103 |
| Correlation | 0.99258 | 0.99258 |

Interpretation:

- The Residual ConvLSTM slightly improves RMSE over the strong persistence baseline.
- MAE is close to the baseline.
- Correlation is effectively tied with persistence.
- Additional historical years are expected to improve rainfall and extreme-event learning.

## 17. Future Enhancements

Planned extensions:

- Add more IMD historical years beyond 2020-2024.
- Extend the pilot from Kerala to all-India grids.
- Integrate INSAT Land Surface Temperature from MOSDAC.
- Integrate INSAT rainfall products from MOSDAC.
- Explore NICES land-surface datasets.
- Add district-level and state-level administrative overlays.
- Improve uncertainty estimation with calibrated ensembles and longer historical validation.
- Add climate-sensitive sector modules:
  - agriculture
  - flood risk
  - water resources
  - heat stress
- Add near-real-time data ingestion.
- Improve rainfall extreme-event validation.

## 18. Team Members

| Name | Role |
|---|---|
| Team Member 1 | Placeholder |
| Team Member 2 | Placeholder |
| Team Member 3 | Placeholder |
| Team Member 4 | Placeholder |

## 19. License

License: Placeholder

Add the final license selected by the team, such as MIT, Apache-2.0, or a hackathon-specific license if required.

## Conclusion

This project demonstrates a working PoC for an AI-powered climate digital twin using India's national IMD datasets. It focuses on Kerala as the selected pilot region and provides rainfall and temperature analysis, short-term forecasting, what-if simulation, geospatial visualization, and model validation.

The system is intentionally modular, making it suitable for future expansion to more datasets, longer time periods, additional Indian regions, satellite products, uncertainty estimation, and climate-sensitive decision-support applications.

