from sklearn.linear_model import LogisticRegression as LR
from sklearn.ensemble import RandomForestClassifier as RF
import xgboost as xgb
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score, precision_score
from sklearn.model_selection import cross_val_score
from pathlib import Path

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

# 