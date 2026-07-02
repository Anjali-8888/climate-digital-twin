import numpy as np
from tensorflow.keras.models import load_model


class ClimateTwin:

    def __init__(self, model, initial_state):
        self.model = model
        self.state = initial_state.copy()

    def step(self):
        delta = self.model.predict(
            self.state[np.newaxis],
            verbose=0
        )[0]
        pred = np.clip(self.state[-1] + delta, 0, 1)
        self.state = np.roll(
            self.state,
            -1,
            axis=0
        )
        self.state[-1] = pred
        return pred

    def what_if(self,
                temp_change=0.0,
                rain_change=0.0):

        modified = self.state.copy()

        # Channel 0 = Rainfall
        modified[:, :, :, 0] += rain_change

        # Channel 1 = Max Temp
        modified[:, :, :, 1] += temp_change

        # Channel 2 = Min Temp
        modified[:, :, :, 2] += temp_change

        modified = np.clip(modified, 0, 1)

        delta = self.model.predict(
            modified[np.newaxis],
            verbose=0
        )[0]
        pred = np.clip(modified[-1] + delta, 0, 1)
        return pred

    def forecast(self, days=7):

        predictions = []

        for _ in range(days):
            pred = self.step()
            predictions.append(pred)

        return np.array(predictions)


# --------------------------
# TESTING CODE
# --------------------------

if __name__ == "__main__":

    print("Loading model...")

    model = load_model(
        "models/climate_digital_twin.keras"
    )

    print("Loading test data...")

    X_test = np.load(
        "data/processed/X_test.npy"
    )

    print("Initializing Digital Twin...")

    twin = ClimateTwin(
        model,
        X_test[0]
    )

    print("\nPredicting next day...")

    pred = twin.step()

    print("Prediction shape:", pred.shape)

    print("\nRunning 7-day forecast...")

    forecast = twin.forecast(7)

    print("Forecast shape:", forecast.shape)

    print("\nRunning What-If Scenario...")

    scenario = twin.what_if(
        temp_change=0.05,
        rain_change=-0.05
    )

    print("Scenario shape:", scenario.shape)

    print("\nDigital Twin working successfully. ✅")