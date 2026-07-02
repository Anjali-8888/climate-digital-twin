import sys
import pickle

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error
from streamlit_folium import st_folium

sys.path.insert(0, "src")

from data_loader import (
    RAINFALL_LAT,
    RAINFALL_LON,
    LAT_MIN,
    LAT_MAX,
    LON_MIN,
    LON_MAX,
)
from uncertainty import DEFAULT_MC_RUNS, mc_dropout_forecast
from channel_config import CURRENT_CHANNELS, FUTURE_CHANNELS


lat = RAINFALL_LAT[(RAINFALL_LAT >= LAT_MIN) & (RAINFALL_LAT <= LAT_MAX)]
lon = RAINFALL_LON[(RAINFALL_LON >= LON_MIN) & (RAINFALL_LON <= LON_MAX)]


def inverse_transform(data, scaler):
    shape = data.shape
    return scaler.inverse_transform(data.reshape(-1, 1)).reshape(shape)


def inverse_diff(normalized_diff, scaler):
    data_range = scaler.data_max_[0] - scaler.data_min_[0]
    return normalized_diff * data_range


def residual_predict(model, X):
    delta = model.predict(X, verbose=0)
    return np.clip(X[:, -1] + delta, 0, 1)


def safe_float(value):
    return float(np.asarray(value).item())


def risk_level(value, low, high):
    if value >= high:
        return "High"
    if value >= low:
        return "Medium"
    return "Low"


def add_risk_cards(rain_mm, max_temp_c):
    flood = risk_level(np.nanmean(rain_mm), 20, 50)
    heat = risk_level(np.nanmax(max_temp_c), 34, 38)
    drought = "High" if np.nanmean(rain_mm) < 1 else "Low"

    c1, c2, c3 = st.columns(3)
    c1.metric("Flood Risk", flood, f"{np.nanmean(rain_mm):.1f} mm/day")
    c2.metric("Heat Stress Risk", heat, f"{np.nanmax(max_temp_c):.1f} °C")
    c3.metric("Drought Signal", drought, f"{np.nanmean(rain_mm):.1f} mm/day")


def add_rainfall_map(rain_real):
    m = folium.Map(
        location=[10.2, 76.2],
        zoom_start=7,
        tiles="CartoDB dark_matter",
    )

    folium.Rectangle(
        bounds=[[LAT_MIN, LON_MIN], [LAT_MAX, LON_MAX]],
        color="#ff4444",
        fill=True,
        fill_color="#ff4444",
        fill_opacity=0.15,
        tooltip="Kerala Pilot Region",
    ).add_to(m)

    for i, la in enumerate(lat):
        for j, lo in enumerate(lon):
            val = safe_float(rain_real[i, j])
            la_f = safe_float(la)
            lo_f = safe_float(lo)

            clipped = max(0.0, min(val, 50.0))
            intensity = int((clipped / 50.0) * 255)
            color = f"#0000{intensity:02x}"
            radius = float(3.0 + min(clipped / 8.0, 8.0))

            folium.CircleMarker(
                location=[la_f, lo_f],
                radius=radius,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.75,
                tooltip=(
                    f"Lat: {la_f:.2f}, Lon: {lo_f:.2f}<br>"
                    f"Rainfall: {val:.1f} mm/day"
                ),
            ).add_to(m)

    m.fit_bounds([[LAT_MIN, LON_MIN], [LAT_MAX, LON_MAX]])
    st_folium(m, width=760, height=460)


def plot_field(data, title, scale, zmin, zmax, unit):
    df = pd.DataFrame(
        data,
        index=np.round(lat, 2),
        columns=np.round(lon, 2),
    )
    fig = px.imshow(
        df,
        color_continuous_scale=scale,
        title=title,
        zmin=zmin,
        zmax=zmax,
    )
    fig.update_layout(
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        coloraxis_colorbar_title=unit,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)


def uncertainty_to_real_units(std_data, scaler):
    """Convert normalized standard deviation to physical units."""
    return inverse_diff(std_data, scaler)


def percentage_change(new_value, old_value, epsilon=1e-6):
    """Return percentage change while avoiding divide-by-zero."""
    denominator = max(abs(float(old_value)), epsilon)
    return ((float(new_value) - float(old_value)) / denominator) * 100.0


def add_uncertainty_note():
    st.caption(
        "Uncertainty and confidence are approximate model uncertainty estimates "
        "from Monte Carlo Dropout inference. They are not calibrated "
        "meteorological probabilities."
    )


@st.cache_resource
def load_model():
    import tensorflow as tf

    return tf.keras.models.load_model("models/climate_digital_twin.keras")


@st.cache_data
def load_data():
    X_test = np.load("data/processed/X_test.npy")
    y_test = np.load("data/processed/y_test.npy")

    with open("data/processed/scaler_rainfall.pkl", "rb") as f:
        scaler_rain = pickle.load(f)
    with open("data/processed/scaler_maxtemp.pkl", "rb") as f:
        scaler_maxt = pickle.load(f)
    with open("data/processed/scaler_mintemp.pkl", "rb") as f:
        scaler_mint = pickle.load(f)

    return X_test, y_test, scaler_rain, scaler_maxt, scaler_mint


st.set_page_config(
    page_title="AI Digital Twin of India's Climate",
    page_icon="🛰️",
    layout="wide",
)

st.markdown(
    """
    <div style='background: linear-gradient(90deg, #0a0a2e, #1a1a5e);
                padding: 22px; border-radius: 10px; margin-bottom: 22px;
                border: 1px solid #4444aa;'>
        <h1 style='color: #ffffff; text-align: center; margin:0;'>
            🛰️ AI-Powered Digital Twin of India's Climate
        </h1>
        <p style='color: #aaaaff; text-align: center; margin:8px 0 0 0;'>
            Using National Datasets | ISRO PoC | Pilot Region: Kerala
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

model = load_model()
X_test, y_test, scaler_rain, scaler_maxt, scaler_mint = load_data()

with st.sidebar:
    st.markdown(
        """
        <div style='background:#1a1a5e; padding:12px;
                    border-radius:8px; text-align:center;'>
            <h3 style='color:white; margin:0;'>🛰️ ISRO PoC</h3>
            <p style='color:#aaaaff; margin:0; font-size:12px;'>
                Digital Twin Controls
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.success("Model Loaded ✅")
    st.success("Data Loaded ✅")
    st.markdown("---")

    st.markdown("**⚙️ Navigation**")
    page = st.radio(
        "Select Page",
        ["📊 Dashboard", "🔮 Forecast", "🌡️ What-If Simulator"],
    )

    st.markdown("---")
    st.markdown(
        """
        <div style='font-size:12px; color:#999;'>
            <b>Data Sources:</b><br>
            • IMD Gridded Rainfall<br>
            • IMD Max Temperature<br>
            • IMD Min Temperature<br>
            <br>
            <b>Model:</b> Residual ConvLSTM2D<br>
            <b>Region:</b> Kerala<br>
            <b>Period:</b> 2020-2024
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Future dataset-ready channels"):
        st.caption(
            "Framework placeholders only. Current model still uses IMD rainfall, "
            "max temp, and min temp."
        )
        for channel in CURRENT_CHANNELS:
            st.write(f"Implemented: {channel['display_name']} ({channel['source']})")
        for channel in FUTURE_CHANNELS:
            st.write(f"Planned: {channel['display_name']} ({channel['source']})")


if page == "📊 Dashboard":
    st.subheader("📊 Current Climate State - Kerala")

    sample_idx = st.slider("Select Day", 0, len(X_test) - 1, 0)
    sample = y_test[sample_idx]

    rain_real = inverse_transform(sample[:, :, 0], scaler_rain)
    maxt_real = inverse_transform(sample[:, :, 1], scaler_maxt)
    mint_real = inverse_transform(sample[:, :, 2], scaler_mint)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🌧️ Avg Rainfall", f"{np.nanmean(rain_real):.1f} mm/day")
    m2.metric("🌡️ Avg Max Temp", f"{np.nanmean(maxt_real):.1f} °C")
    m3.metric("🌡️ Avg Min Temp", f"{np.nanmean(mint_real):.1f} °C")
    m4.metric("📅 Day Index", f"{sample_idx}")

    st.markdown("---")
    st.subheader("🚦 Climate Risk Indicators")
    add_risk_cards(rain_real, maxt_real)

    st.markdown("---")
    st.subheader("🗺️ Pilot Region - Kerala, India")

    col_map, col_info = st.columns([2, 1])

    with col_map:
        add_rainfall_map(rain_real)

    with col_info:
        st.markdown(
            """
            <div style='background:#1a1a5e; padding:16px;
                        border-radius:8px; margin-top:8px;'>
                <h4 style='color:white;'>📍 Region Info</h4>
                <p style='color:#aaaaff;'>
                <b>State:</b> Kerala, India<br><br>
                <b>Lat Range:</b> 8.0°N - 12.5°N<br>
                <b>Lon Range:</b> 74.5°E - 77.5°E<br><br>
                <b>Grid Size:</b> 19 x 12<br>
                <b>Resolution:</b> 0.25° x 0.25°<br><br>
                <b>Data Period:</b> 2020-2024<br>
                <b>Variables:</b><br>
                • Rainfall (mm/day)<br>
                • Max Temp (°C)<br>
                • Min Temp (°C)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🌧️ Rainfall")
        plot_field(rain_real, "Rainfall (mm/day)", "Blues", 0, 50, "mm/day")

    with col2:
        st.markdown("### 🌡️ Max Temperature")
        plot_field(maxt_real, "Max Temperature (°C)", "Reds", 20, 45, "°C")

    with col3:
        st.markdown("### 🌡️ Min Temperature")
        plot_field(mint_real, "Min Temperature (°C)", "Oranges", 15, 35, "°C")

    st.markdown("---")
    st.subheader("📈 Model Validation Metrics")

    y_true = y_test
    y_pred = residual_predict(model, X_test)
    baseline = X_test[:, -1]

    rmse = np.sqrt(mean_squared_error(y_true.flatten(), y_pred.flatten()))
    mae = mean_absolute_error(y_true.flatten(), y_pred.flatten())
    corr = np.corrcoef(y_true.flatten(), y_pred.flatten())[0, 1]

    b_rmse = np.sqrt(mean_squared_error(y_true.flatten(), baseline.flatten()))
    b_mae = mean_absolute_error(y_true.flatten(), baseline.flatten())
    b_corr = np.corrcoef(y_true.flatten(), baseline.flatten())[0, 1]

    comp_df = pd.DataFrame(
        {
            "Model": ["Persistence Baseline", "Residual ConvLSTM"],
            "RMSE": [f"{b_rmse:.4f}", f"{rmse:.4f}"],
            "MAE": [f"{b_mae:.4f}", f"{mae:.4f}"],
            "Correlation": [f"{b_corr:.4f}", f"{corr:.4f}"],
        }
    )
    st.table(comp_df)

    st.markdown("#### Variable-wise RMSE")

    rows = []
    names = ["Rainfall", "Max Temp", "Min Temp"]
    for channel, name in enumerate(names):
        model_rmse = np.sqrt(
            mean_squared_error(
                y_true[:, :, :, channel].flatten(),
                y_pred[:, :, :, channel].flatten(),
            )
        )
        base_rmse = np.sqrt(
            mean_squared_error(
                y_true[:, :, :, channel].flatten(),
                baseline[:, :, :, channel].flatten(),
            )
        )
        rows.append(
            {
                "Variable": name,
                "Baseline RMSE": f"{base_rmse:.4f}",
                "ConvLSTM RMSE": f"{model_rmse:.4f}",
            }
        )

    st.table(pd.DataFrame(rows))

    metric_chart_df = pd.DataFrame(
        {
            "Metric": ["RMSE", "RMSE", "MAE", "MAE"],
            "Model": [
                "Persistence Baseline",
                "Residual ConvLSTM",
                "Persistence Baseline",
                "Residual ConvLSTM",
            ],
            "Value": [b_rmse, rmse, b_mae, mae],
        }
    )
    fig = px.bar(
        metric_chart_df,
        x="Metric",
        y="Value",
        color="Model",
        barmode="group",
        title="Validation Metrics: Baseline vs Residual ConvLSTM",
    )
    st.plotly_chart(fig, use_container_width=True)


elif page == "🔮 Forecast":
    st.subheader("🔮 7-Day Climate Forecast - Kerala")

    from twin import ClimateTwin

    sample_idx = st.slider("Select Starting Day", 0, len(X_test) - 1, 0)
    mc_runs = st.slider(
        "Monte Carlo inference runs",
        min_value=5,
        max_value=50,
        value=DEFAULT_MC_RUNS,
        step=5,
        help="Used only for approximate Monte Carlo Dropout uncertainty estimation.",
    )
    initial_state = X_test[sample_idx]
    twin = ClimateTwin(model, initial_state)

    if st.button("▶️ Run Forecast"):
        with st.spinner("Running AI forecast..."):
            preds = twin.forecast(days=7)

        with st.spinner("Estimating approximate uncertainty..."):
            uncertainty = mc_dropout_forecast(
                model,
                initial_state,
                days=7,
                runs=mc_runs,
            )

        st.success("Forecast complete! ✅")

        days = [f"Day {i + 1}" for i in range(7)]

        rain_maps = [inverse_transform(preds[i, :, :, 0], scaler_rain) for i in range(7)]
        maxt_maps = [inverse_transform(preds[i, :, :, 1], scaler_maxt) for i in range(7)]
        mint_maps = [inverse_transform(preds[i, :, :, 2], scaler_mint) for i in range(7)]

        rain_vals = [np.nanmean(x) for x in rain_maps]
        maxt_vals = [np.nanmean(x) for x in maxt_maps]
        mint_vals = [np.nanmean(x) for x in mint_maps]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=days,
                y=rain_vals,
                name="Rainfall (mm/day)",
                line=dict(color="#1f77b4", width=3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=days,
                y=maxt_vals,
                name="Max Temp (°C)",
                line=dict(color="#d62728", width=3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=days,
                y=mint_vals,
                name="Min Temp (°C)",
                line=dict(color="#ff7f0e", width=3),
            )
        )
        fig.update_layout(
            title="7-Day Climate Forecast - Kerala",
            xaxis_title="Day",
            yaxis_title="Value",
            legend_title="Variable",
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

        mc_std = uncertainty["std"]
        rain_unc_maps = [
            uncertainty_to_real_units(mc_std[i, :, :, 0], scaler_rain)
            for i in range(7)
        ]
        maxt_unc_maps = [
            uncertainty_to_real_units(mc_std[i, :, :, 1], scaler_maxt)
            for i in range(7)
        ]
        mint_unc_maps = [
            uncertainty_to_real_units(mc_std[i, :, :, 2], scaler_mint)
            for i in range(7)
        ]

        st.markdown("---")
        st.subheader("Approximate Forecast Uncertainty")
        add_uncertainty_note()
        u1, u2, u3, u4 = st.columns(4)
        u1.metric("Confidence Score", f"{uncertainty['overall_confidence']:.1f}%")
        u2.metric("Rainfall Std", f"{np.nanmean(rain_unc_maps[-1]):.2f} mm/day")
        u3.metric("Max Temp Std", f"{np.nanmean(maxt_unc_maps[-1]):.2f} °C")
        u4.metric("Min Temp Std", f"{np.nanmean(mint_unc_maps[-1]):.2f} °C")

        st.markdown("---")
        st.subheader("🚦 Forecast Risk Indicators")
        add_risk_cards(rain_maps[-1], maxt_maps[-1])

        st.markdown("---")
        st.subheader("📍 Day 1 Forecast Maps")

        c1, c2, c3 = st.columns(3)

        with c1:
            plot_field(rain_maps[0], "Rainfall Day 1 (mm/day)", "Blues", 0, 50, "mm/day")

        with c2:
            plot_field(maxt_maps[0], "Max Temp Day 1 (°C)", "Reds", 20, 45, "°C")

        with c3:
            plot_field(mint_maps[0], "Min Temp Day 1 (°C)", "Oranges", 15, 35, "°C")

        st.markdown("---")
        st.subheader("Day 1 Uncertainty Heatmaps")
        add_uncertainty_note()
        uhm1, uhm2, uhm3 = st.columns(3)

        with uhm1:
            plot_field(
                rain_unc_maps[0],
                "Rainfall Uncertainty Std (mm/day)",
                "Viridis",
                0,
                10,
                "mm/day",
            )

        with uhm2:
            plot_field(
                maxt_unc_maps[0],
                "Max Temp Uncertainty Std (°C)",
                "Viridis",
                0,
                3,
                "°C",
            )

        with uhm3:
            plot_field(
                mint_unc_maps[0],
                "Min Temp Uncertainty Std (°C)",
                "Viridis",
                0,
                3,
                "°C",
            )


elif page == "🌡️ What-If Simulator":
    st.subheader("🌡️ What-If Scenario Simulator")
    st.markdown("Explore how rainfall and temperature perturbations affect Kerala.")

    from twin import ClimateTwin

    sample_idx = st.slider("Select Starting Day", 0, len(X_test) - 1, 0)
    initial_state = X_test[sample_idx]
    twin = ClimateTwin(model, initial_state)

    scenario = st.selectbox(
        "Select a preset scenario:",
        [
            "Custom",
            "🌊 Flood (+30% rain)",
            "🔥 Heatwave (+2°C equivalent)",
            "🏜️ Drought (-30% rain)",
        ],
    )

    col1, col2 = st.columns(2)

    with col1:
        temp_change = st.slider(
            "🌡️ Temperature Change (normalized)",
            -0.3,
            0.3,
            0.0,
            0.01,
        )

    with col2:
        rain_change = st.slider(
            "🌧️ Rainfall Change (normalized)",
            -0.3,
            0.3,
            0.0,
            0.01,
        )

    if scenario == "🌊 Flood (+30% rain)":
        rain_change = 0.3
    elif scenario == "🔥 Heatwave (+2°C equivalent)":
        temp_change = 0.2
    elif scenario == "🏜️ Drought (-30% rain)":
        rain_change = -0.3

    if st.button("🚀 Run Scenario"):
        with st.spinner("Simulating scenario..."):
            normal_pred = twin.what_if(0, 0)
            scenario_pred = twin.what_if(temp_change, rain_change)
            diff = scenario_pred - normal_pred

        normal_rain = inverse_transform(normal_pred[:, :, 0], scaler_rain)
        scenario_rain = inverse_transform(scenario_pred[:, :, 0], scaler_rain)

        normal_maxt = inverse_transform(normal_pred[:, :, 1], scaler_maxt)
        scenario_maxt = inverse_transform(scenario_pred[:, :, 1], scaler_maxt)

        normal_mint = inverse_transform(normal_pred[:, :, 2], scaler_mint)
        scenario_mint = inverse_transform(scenario_pred[:, :, 2], scaler_mint)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### 🔵 Normal Prediction")
            plot_field(normal_rain, "Rainfall - Normal (mm/day)", "Blues", 0, 50, "mm/day")

        with col2:
            st.markdown("### 🔴 Scenario Prediction")
            plot_field(scenario_rain, "Rainfall - Scenario (mm/day)", "Blues", 0, 50, "mm/day")

        st.markdown("---")
        st.subheader("📊 Impact Summary")

        rain_diff = np.nanmean(inverse_diff(diff[:, :, 0], scaler_rain))
        maxt_diff = np.nanmean(inverse_diff(diff[:, :, 1], scaler_maxt))
        mint_diff = np.nanmean(inverse_diff(diff[:, :, 2], scaler_mint))

        m1, m2, m3 = st.columns(3)
        m1.metric("🌧️ Rainfall Change", f"{rain_diff:.2f} mm/day")
        m2.metric("🌡️ Max Temp Change", f"{maxt_diff:.2f} °C")
        m3.metric("🌡️ Min Temp Change", f"{mint_diff:.2f} °C")

        st.markdown("#### Percentage Change Indicators")
        normal_rain_mean = np.nanmean(normal_rain)
        scenario_rain_mean = np.nanmean(scenario_rain)
        normal_maxt_mean = np.nanmean(normal_maxt)
        scenario_maxt_mean = np.nanmean(scenario_maxt)
        normal_mint_mean = np.nanmean(normal_mint)
        scenario_mint_mean = np.nanmean(scenario_mint)

        p1, p2, p3 = st.columns(3)
        p1.metric(
            "Rainfall % Change",
            f"{percentage_change(scenario_rain_mean, normal_rain_mean):.1f}%",
        )
        p2.metric(
            "Max Temp % Change",
            f"{percentage_change(scenario_maxt_mean, normal_maxt_mean):.1f}%",
        )
        p3.metric(
            "Min Temp % Change",
            f"{percentage_change(scenario_mint_mean, normal_mint_mean):.1f}%",
        )

        st.markdown("---")
        st.subheader("🚦 Scenario Risk Indicators")
        add_risk_cards(scenario_rain, scenario_maxt)

        st.markdown("---")
        st.subheader("Difference Maps")

        d1, d2, d3 = st.columns(3)

        with d1:
            plot_field(
                scenario_rain - normal_rain,
                "Rainfall Difference (mm/day)",
                "RdBu",
                -20,
                20,
                "mm/day",
            )

        with d2:
            plot_field(
                scenario_maxt - normal_maxt,
                "Max Temp Difference (°C)",
                "RdBu_r",
                -5,
                5,
                "°C",
            )

        with d3:
            plot_field(
                scenario_mint - normal_mint,
                "Min Temp Difference (°C)",
                "RdBu_r",
                -5,
                5,
                "°C",
            )