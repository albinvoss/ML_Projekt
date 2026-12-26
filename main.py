from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression as LR
from sklearn.ensemble import RandomForestClassifier as RF
from xgboost import XGBClassifier as xgb
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score, precision_score
from sklearn.model_selection import cross_val_score, train_test_split
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer


# Init CSV files to Dataframes

DATA_DIR = (
    Path(__file__).resolve().parent
    / "DATA_AND_EXAMPLE"
    / "Dataset"
)

physiology = pd.read_csv(DATA_DIR / "Physiology.csv", parse_dates=["date"])
labels = pd.read_csv(DATA_DIR / "Labels.csv", parse_dates=["date"])
demographics = pd.read_csv(DATA_DIR / "Demographics.csv")
activity = pd.read_csv(DATA_DIR / "Activity.csv")

# Check for missing values

print(physiology.isna().sum())
print(labels.isna().sum())
print(demographics.isna().sum())
print(activity.isna().sum())

# Check for zero values in physiology table
print((physiology["value"] == 0).sum())

# Merging Demographics table into the Physiology table

extended_physiology = physiology.merge(demographics, on="patient_id", how="left")

# personal df:s

personal_dfs = {}

for (patient_id, device_type), group in extended_physiology.groupby(["patient_id", "device_type"]):
    personal_dfs[(patient_id, device_type)] = group.reset_index(drop=True)

print(personal_dfs)

# Plot to visualize the distribution of health alerts

alert_counts = (labels["type"].value_counts(normalize=True) * 100).round(2)  


plt.figure(figsize=(10, 5))

alert_counts.plot(kind="barh")

plt.title("Distribution of Health Alerts")
plt.xlabel("Percentage of Alerts")
plt.ylabel("Alert Type")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()




lr_pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", LR(random_state=42))])

rf_pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", RF(random_state=42))])

xgb_pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", xgb(random_state=42))])

# x_train, x_test, y_train, y_test = train_test_split()


# When fridge open and close 8 time in 8 second, maybe fault meybe check later


# Make DF alert next 24 hours



# Define the time windows used for feature extraction and prediction
observation_window = pd.Timedelta(hours=48)  # Use measurements from the past 48 hours
prediction_window = pd.Timedelta(hours=24)   # Predict alerts within the next 24 hours
step_size = pd.Timedelta(hours=24)           # Move the sliding window forward by 24 hours

# List to store all generated samples
samples = []

# Iterate through each patient and their physiology measurements
for patient_id, group in extended_physiology.groupby("patient_id"):

    # Retrieve all recorded health alerts for the current patient
    patient_labels = labels[labels["patient_id"] == patient_id]

    # Define the first prediction time, allowing for a full observation window
    start = group["date"].min() + observation_window

    # Define the last prediction time, allowing for a full prediction window
    end = group["date"].max() - prediction_window

    # Slide the window forward for the current patient
    # t represents the point in time at which a prediction is made
    for t in pd.date_range(start, end, freq=step_size):

        # Retrieve physiology measurements within the observation window
        past_data = group[
            (group["date"] > t - observation_window) &
            (group["date"] <= t)
        ]

        # Skip the current window if no physiology measurements are available
        if past_data.empty:
            continue

        # Retrieve health alerts occurring within the prediction window
        # Exclude alerts occurring at the current prediction time
        future_alerts = patient_labels[
            (patient_labels["date"] > t) &
            (patient_labels["date"] <= t + prediction_window)
        ]

        # Create a sample containing demographic information and the target variable
        # The target is 1 if at least one future alert exists, otherwise 0
        sample = {
            "patient_id": patient_id,
            "date": t,
            "age": group["age"].iloc[0],
            "sex": group["sex"].iloc[0],
            "alert_next_24h": int(not future_alerts.empty)
        }

        # Separate physiology measurements by device type within the observation window
        for device_type, device_group in past_data.groupby("device_type"):

            # Calculate statistical features for each device type
            sample[f"{device_type}_mean"] = device_group["value"].mean()
            sample[f"{device_type}_std"] = device_group["value"].std()
            sample[f"{device_type}_min"] = device_group["value"].min()
            sample[f"{device_type}_max"] = device_group["value"].max()

        # Add the generated sample to the list of samples
        samples.append(sample)

# Convert all generated samples into a DataFrame for machine learning
sample_dataset = pd.DataFrame(samples)



# with and without agitation, this may be only for activity table
# merge labels DF into the extended physiology table
# pd.Timedelta(hours=...)
# divide into train adn test data
# pipeline
# cross val
# fit best
# Merge acitivty table into extended physiology
# repeat test and train steps with and without health alerts
