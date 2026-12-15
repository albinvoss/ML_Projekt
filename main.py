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

# Init CSV files to Dataframes

DATA_DIR = (
    Path(__file__).resolve().parent
    / "DATA_AND_EXAMPLE"
    / "Dataset"
)

physiology = pd.read_csv(DATA_DIR / "Physiology.csv")
labels = pd.read_csv(DATA_DIR / "Labels.csv")
demographics = pd.read_csv(DATA_DIR / "Demographics.csv")
activity = pd.read_csv(DATA_DIR / "Activity.csv")

# Check for missing values

print(physiology.isna().sum())
print(labels.isna().sum())
print(demographics.isna().sum())
print(activity.isna().sum())
print((physiology["value"] == 0).sum())

# Merging Demographics table into the Physiology table

extended_physiology = physiology.merge(demographics, on="patient_id", how="left")

# personal df:s

personal_dfs = {}

for (patient_id, device_type), group in extended_physiology.groupby(["patient_id", "device_type"]):
    personal_dfs[(patient_id, device_type)] = group.reset_index(drop=True)

print(personal_dfs)

print(labels["type"].value_counts())

lr_pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", LR(random_state=42))])

rf_pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", RF(random_state=42))])

xgb_pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", xgb(random_state=42))])

# x_train, x_test, y_train, y_test = train_test_split()


# When fridge open and close 8 time in 8 second, maybe fault meybe check later


# Make DF alert next 24 hours
# Mean both BP, heartrate, weight, ... (for the past 48/24/72 etc hours)
# with and without agitation, this may be only for activity table
# merge labels DF into the extended physiology table
# pd.Timedelta(hours=...)
# divide into train adn test data
# pipeline
# cross val
# fit best
# Merge acitivty table into extended physiology
# repeat test and train steps with and without health alerts
