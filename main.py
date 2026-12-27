from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression as LR
from sklearn.ensemble import RandomForestClassifier as RF
from xgboost import XGBClassifier as xgb
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score, precision_score
from sklearn.model_selection import cross_val_score, GroupShuffleSplit, StratifiedGroupKFold
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE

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

# print(extended_physiology["device_type"].value_counts())

print(labels["type"].value_counts())

plt.figure(figsize=(10, 5))

alert_counts.plot(kind="barh")

plt.title("Distribution of Health Alerts")
plt.xlabel("Percentage of Alerts")
plt.ylabel("Alert Type")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()


# x_train, x_test, y_train, y_test = train_test_split()


# When fridge open and close 8 time in 8 second, maybe fault meybe check later


# Make DF alert next 24 hours


observation_window = pd.Timedelta(hours=48)  # Use measurements from the past 48 hours
prediction_window = pd.Timedelta(hours=24)   # Predict alerts within the next 24 hours
step_size = pd.Timedelta(hours=24)           # Move the sliding window forward by 24 hours


prediction_columns = ["patient_id", "date", "age", "sex",
                     "body_temperature_mean", "body_temperature_std",
                     "systolic_blood_pressure_mean", "systolic_blood_pressure_std",
                     "diastolic_blood_pressure_mean", "diastolic_blood_pressure_std",
                     "heart_rate_mean", "heart_rate_std",
                     "body_weight_mean", "body_weight_std",
                     "O/E_ratio_mean", "O/E_ratio_std",
                     "body_water_mean", "body_water_std",
                     "skin_temperature_mean", "skin_temperature_std",
                     "alert_next_24h"]
prediction_column_set = set(prediction_columns)
prediction_samples = []

device_type_columns = {
    "Body Temperature": "body_temperature",
    "Body weight": "body_weight",
    "Diastolic blood pressure": "diastolic_blood_pressure",
    "Heart rate": "heart_rate",
    "O/E - muscle mass": "O/E_ratio",
    "Skin Temperature": "skin_temperature",
    "Systolic blood pressure": "systolic_blood_pressure",
    "Total body water": "body_water",
}



for row in extended_physiology.drop_duplicates(subset=["patient_id", "date"]).itertuples():
    patient_id = row.patient_id
    current_time = row.date

    # Define the observation window for the current time
    observation_start = current_time - observation_window
    observation_end = current_time

    # Filter physiology measurements within the observation window
    past_data = extended_physiology[
        (extended_physiology["patient_id"] == patient_id) &
        (extended_physiology["date"] > observation_start) &
        (extended_physiology["date"] <= observation_end)
    ]

    # Skip if no physiology measurements are available in the observation window
    if past_data.empty:
        continue

    # Define the prediction window for the current time
    prediction_start = current_time
    prediction_end = current_time + prediction_window

    # Filter health alerts within the prediction window
    future_alerts = labels[
        (labels["patient_id"] == patient_id) &
        (labels["date"] > prediction_start) &
        (labels["date"] <= prediction_end)
    ]

    # Create a sample containing demographic information and the target variable
    sample = {
        "patient_id": patient_id,
        "date": current_time,
        "age": row.age,
        "sex": row.sex,
        "alert_next_24h": int(not future_alerts.empty)
    }

    # Calculate statistical features for each device type within the observation window
    for device_type, device_group in past_data.groupby("device_type"):
        feature_name = device_type_columns.get(device_type, device_type)
        sample[f"{feature_name}_mean"] = device_group["value"].mean()
        sample[f"{feature_name}_std"] = device_group["value"].std()

    # If body weight is missing, retrieve the latest known body weight
    if pd.isna(sample.get("body_weight_mean", np.nan)):

        previous_weights = extended_physiology[
            (extended_physiology["patient_id"] == patient_id) &
            (extended_physiology["device_type"] == "Body weight") &
            (extended_physiology["date"] <= current_time)
        ].dropna(subset=["value"])

        if not previous_weights.empty:
            latest_weight = previous_weights.sort_values("date").iloc[-1]

            sample["body_weight_mean"] = latest_weight["value"]



    # Keep feature columns in the order they first appear.
    for column in sample:
        if column not in prediction_column_set:
            prediction_columns.append(column)
            prediction_column_set.add(column)
    prediction_samples.append(sample)


prediction_df = pd.DataFrame(prediction_samples).reindex(columns=prediction_columns)


# print(prediction_df.shape)
# print(prediction_df.columns.tolist())
print(prediction_df)


# Check how many patients have alerts in the next 24 hours
print(
    prediction_df.groupby("patient_id")["alert_next_24h"]
    .value_counts()
    .unstack(fill_value=0)
)





missing_percentage = (
    prediction_df.isna().mean() * 100
).sort_values(ascending=False)

print(missing_percentage.round(2))


plt.figure(figsize=(10, 7))

missing_percentage.plot(kind="barh")

plt.title("Percentage of Missing Values per Feature")
plt.xlabel("Percentage of Missing Values")
plt.ylabel("Feature")
plt.xlim(0, 100)
plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()


# Drop columns with more than 50% missing values, We choose to keep
# "body_water" since there are 68 body water alerts in labels
"""prediction_df = prediction_df.drop(columns=[
    "skin_temperature_mean",
    "skin_temperature_std",
    "O/E_ratio_mean",
    "O/E_ratio_std"
])"""



prediction_df["age"] = prediction_df["age"].map({
    "(70, 80]": 0,
    "(80, 90]": 1,
    "(90, 110]": 2
})

prediction_df["sex"] = prediction_df["sex"].map({
    "Male": 0,
    "Female": 1
})

# TRAINING HERE 

X = prediction_df.drop(columns=["patient_id", "date", "alert_next_24h"])

y = prediction_df["alert_next_24h"]

# Imputation is needed for Logistic Regression, as it cannot handle missing values
lr_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", StandardScaler()),
    ('smote', SMOTE(sampling_strategy='not majority', k_neighbors=1, random_state=42)),
    ("classifier", LR(
        random_state=42,
        class_weight="balanced",
        max_iter=1000
    ))
])

# Imputation is needed for Random Forest, as it cannot handle missing values
rf_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RF(random_state=42))
])

# No imputation needed for XGBoost, as it can handle missing values internally
xgb_pipeline = Pipeline([("classifier", xgb(random_state=42))])

# Define the models and their corresponding pipelines
groups = prediction_df["patient_id"]

splitter = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=42)

train_idx, test_idx = next(splitter.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

cv = StratifiedGroupKFold(n_splits=5)

# Logistic Regression model training and evaluation

lr_pipeline.fit(X_train, y_train)

y_pred = lr_pipeline.predict(X_test)

precision = cross_val_score(lr_pipeline, X_train, y_train, cv=cv, scoring="precision", groups=groups.iloc[train_idx])
recall = cross_val_score(lr_pipeline, X_train, y_train, cv=cv, scoring="recall", groups=groups.iloc[train_idx])
f1 = cross_val_score(lr_pipeline, X_train, y_train, cv=cv, scoring="f1", groups=groups.iloc[train_idx])

print("Logistic Regression Model Evaluation:\n")
print("F1:", f1.mean())
print("Recall:", recall.mean())
print("Precision:", precision.mean())


print("Training distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting distribution:")
print(y_test.value_counts(normalize=True) * 100)

print("\nPredicted distribution:")
print(pd.Series(y_pred).value_counts())


# with and without agitation, this may be only for activity table
# merge labels DF into the extended physiology table
# pd.Timedelta(hours=...)
# divide into train adn test data
# pipeline
# cross val
# fit best
# Merge acitivty table into extended physiology
# repeat test and train steps with and without health alerts
