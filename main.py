from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import SMOTENC
from sklearn.decomposition import PCA
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import classification_report


DATA_DIR = Path(__file__).resolve().parent / "DATA_AND_EXAMPLE" / "Dataset"
OBSERVATION_WINDOW = pd.Timedelta(hours=48)
PREDICTION_WINDOW = pd.Timedelta(hours=24)
TARGET = "alert_next_24h"
RANDOM_STATE = 42

# The order here determines the feature order in the prediction table.
DEVICE_FEATURES = {
    "Body Temperature": "body_temperature",
    "Systolic blood pressure": "systolic_blood_pressure",
    "Diastolic blood pressure": "diastolic_blood_pressure",
    "Heart rate": "heart_rate",
    "Body weight": "body_weight",
    "O/E - muscle mass": "O/E_ratio",
    "Total body water": "body_water",
    "Skin Temperature": "skin_temperature",
}
AGE_CODES = {"(70, 80]": 0, "(80, 90]": 1, "(90, 110]": 2}
SEX_CODES = {"Male": 0, "Female": 1}


def load_data(data_dir):
    """
    Load the CSV files from the data directory and print the number of missing values in each table.

    Returns:
        measurements (pd.DataFrame): Merged physiology and demographics data.
        labels (pd.DataFrame): Health alert labels.
        activity (pd.DataFrame): Activity data.
    """

    physiology = pd.read_csv(data_dir / "Physiology.csv", parse_dates=["date"])
    labels = pd.read_csv(data_dir / "Labels.csv", parse_dates=["date"])
    demographics = pd.read_csv(data_dir / "Demographics.csv")
    activity = pd.read_csv(data_dir / "Activity.csv")

    for name, table in [
        ("Physiology", physiology),
        ("Labels", labels),
        ("Demographics", demographics),
        ("Activity", activity),
    ]:
        print(f"\nMissing values in {name}")
        print(table.isna().sum())

    measurements = physiology.merge(demographics, on="patient_id", how="left")
    print(measurements.groupby(["patient_id", "device_type"]).size())

    return measurements, labels, activity


def plot_percentages(percentages, title, xlabel, ylabel, height, xlim=None):
    """
    Plot a horizontal bar chart of percentages.

    :param percentages: Series of percentages to plot
    :param title: Title for the plot
    :param xlabel: Label for the x-axis
    :param ylabel: Label for the y-axis
    :param height: Height of the plot
    :param xlim: Limits for the x-axis
    """
    _, ax = plt.subplots(figsize=(10, height))
    percentages.plot.barh(ax=ax)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=xlim)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.show()


def show_alert_distribution(labels):
    """
    Show percentage of different types of health alerts 
    through a bar chart and print the counts of each alert type.
    """

    counts = labels["type"].value_counts()
    print(counts)

    plot_percentages(
        (counts / counts.sum() * 100).round(2),
        "Distribution of Health Alerts",
        "Percentage of Alerts",
        "Alert Type",
        height=5,
    )


def make_sample(row, measurements, alert_dates):
    """
    Create a sample for prediction based on the given row and measurement data.
    """


    # Filter measurements to only include those within the observation window before the prediction time.
    dates = measurements["date"]
    in_window = dates.between(row.date - OBSERVATION_WINDOW, row.date, inclusive="right")
    past = measurements[in_window]
    if past.empty: # No measurements in the observation window, cannot create a sample.
        return None

    # An alert at the prediction time is already known.
    future = alert_dates.between(row.date, row.date + PREDICTION_WINDOW, inclusive="right")
    sample = {
        "patient_id": row.patient_id,
        "date": row.date,
        "age": row.age,
        "sex": row.sex,
        TARGET: int(future.any()),
    }

    # Calculate mean and standard deviation for each device feature in the observation window.
    for device, group in past.groupby("device_type"):
        feature = DEVICE_FEATURES.get(device, device)
        sample[f"{feature}_mean"] = group["value"].mean()
        sample[f"{feature}_std"] = group["value"].std()

    # Use only readings available at prediction time, including those before the window.
    # So, if a device has no readings in the observation window, 
    # we can still use the latest reading before the prediction time.
    history = measurements.loc[dates <= row.date].dropna(subset=["value"])
    latest = history.sort_values("date", kind="stable").drop_duplicates("device_type", keep="last")
    for reading in latest.itertuples():
        feature = DEVICE_FEATURES.get(reading.device_type, reading.device_type)
        sample[f"{feature}_latest"] = reading.value
        if pd.isna(sample.get(f"{feature}_mean")):
            sample[f"{feature}_mean"] = reading.value


    return sample


def build_prediction_table(measurements, labels):
    """
    Build a table with the features:
    - patient_id
    - date
    - age
    - sex
    - 48-hour mean and std per device, with the latest known value filling missing means
    - latest known reading per device

    and the target:
    - whether an alert occurs in the next 24 hours (0 or 1)
    """


    patients = {}
    alerts = {}
    # Group measurements and labels by patient_id for efficient access
    # So that, patients[patient_id] gives all measurements for that patient, 
    # and alerts[patient_id] gives all alert dates for that patient.

    for patient_id, group in measurements.groupby("patient_id"):
        patients[patient_id] = group

    for patient_id, group in labels.groupby("patient_id"):
        alerts[patient_id] = group["date"]

    # Create an empty series to use for patients without alerts (avoid KeyError)
    no_alerts = labels["date"].iloc[:0]

    
    records = []

    # create one prediction point per patient and timestamp
    # (All original measurements are preserved in the patients dictionary)
    points = measurements.drop_duplicates(["patient_id", "date"])

    # "for every unique patient and date, create a sample with the features and target"
    for row in points.itertuples():
        patient_measurements = patients[row.patient_id]
        patient_alerts = alerts.get(row.patient_id, no_alerts)

        # Create a sample for this patient and date
        sample = make_sample(row, patient_measurements, patient_alerts)

        if sample is not None: # make_sample returns None if there are no measurements in the observation window
            records.append(sample)

    features = []
    for name in DEVICE_FEATURES.values():
        features.append(f"{name}_mean")
        features.append(f"{name}_std")
        features.append(f"{name}_latest")


    
    # Define the column order, including patient information,
    # extracted device features and the target variable
    columns = ["patient_id", "date", "age", "sex"] + features + [TARGET]
    table = pd.DataFrame(records)

    return table.reindex(columns=columns)


def show_prediction_summary(table):
    """
    Show a summary of the prediction table, including the distribution
    of the target variable and the percentage of missing values per feature.
    """

    print(table.head())
    print(table.groupby("patient_id")[TARGET].value_counts().unstack(fill_value=0))
    missing = (table.isna().mean() * 100).sort_values(ascending=False)
    print(missing.round(2))
    plot_percentages(
        missing,
        "Percentage of Missing Values per Feature",
        "Percentage of Missing Values",
        "Feature",
        height=7,
        xlim=(0, 100),
    )


def build_pipelines():
    """
    Build and returnthe pipelines we use.
    """



    lr_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                random_state=RANDOM_STATE, class_weight="balanced", max_iter=1000
            )),
        ])

    lr_pipeline_with_smote = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("smote", SMOTE(sampling_strategy="not majority", k_neighbors=5, random_state=RANDOM_STATE)),
            ("classifier", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ])

    lr_pipeline_with_smote_and_PCA = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95)),
            ("smote", SMOTE(sampling_strategy="not majority", k_neighbors=5, random_state=RANDOM_STATE)),
            ("classifier", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ])
    
    rf_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(random_state=RANDOM_STATE)),
        ])

    rf_pipeline_with_smote = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("smote", SMOTE(sampling_strategy="not majority", k_neighbors=5, random_state=RANDOM_STATE)),
            ("classifier", RandomForestClassifier(random_state=RANDOM_STATE)),
        ])

    rf_pipeline_with_smote_and_pca = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("smote", SMOTE(sampling_strategy="not majority", k_neighbors=5, random_state=RANDOM_STATE)),
            ("pca", PCA(n_components=0.95)),
            ("classifier", RandomForestClassifier(random_state=RANDOM_STATE)),
        ])

    xgb_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", XGBClassifier(random_state=RANDOM_STATE))
        ])

    xgb_pipeline_with_pca = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("pca", PCA(n_components=0.95)),
        ("classifier", XGBClassifier(random_state=RANDOM_STATE)),
    ])


    return lr_pipeline, lr_pipeline_with_smote, lr_pipeline_with_smote_and_PCA, rf_pipeline, rf_pipeline_with_smote, rf_pipeline_with_smote_and_pca, xgb_pipeline, xgb_pipeline_with_pca


def evaluate_model(name, pipeline, table, threshold=0.5):
    features = table.drop(columns=["patient_id", "date", TARGET])
    features["age"] = features["age"].map(AGE_CODES)
    features["sex"] = features["sex"].map(SEX_CODES)
    target = table[TARGET]
    groups = table["patient_id"]

    # Keep each patient's samples together in both the holdout and validation folds.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train, test = next(splitter.split(features, target, groups))
    x_train, y_train = features.iloc[train], target.iloc[train]
    scores = cross_validate(
        pipeline,
        x_train,
        y_train,
        groups=groups.iloc[train],
        cv=StratifiedGroupKFold(n_splits=5),
        scoring=["precision", "recall", "f1"],
    )
    print(f"\n{name} Model Evaluation (cross-validation)")
    print("F1:", scores["test_f1"].mean())
    print("Recall:", scores["test_recall"].mean())
    print("Precision:", scores["test_precision"].mean())

    pipeline.fit(x_train, y_train)

    probabilities = pipeline.predict_proba(features.iloc[test])[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # predictions = pipeline.predict(features.iloc[test])
    
    print("\nTraining distribution:")
    print(y_train.value_counts(normalize=True) * 100)
    print("\nTesting distribution:")
    print(target.iloc[test].value_counts(normalize=True) * 100)
    print("\nPredicted distribution:")
    print(pd.Series(predictions).value_counts())

    print("\nTest-set evaluation:", file=open("test_results.txt", "a"))
    print(classification_report(target.iloc[test], predictions, zero_division=0))



def main():
    measurements, labels, activity = load_data(DATA_DIR)
    show_alert_distribution(labels)
    table = build_prediction_table(measurements, labels)
    show_prediction_summary(table)


    lr_pipeline, lr_pipeline_with_smote, lr_pipeline_with_smote_and_pca, rf_pipeline, rf_pipeline_with_smote, rf_pipeline_with_smote_and_pca, xgb_pipeline, xgb_pipeline_with_pca = build_pipelines()
    
    evaluate_model("Logistic Regression", lr_pipeline, table)

    evaluate_model("Logistic Regression with SMOTE", lr_pipeline_with_smote, table)

    evaluate_model("Logistic Regression with SMOTE and PCA", lr_pipeline_with_smote_and_pca, table)

    evaluate_model("Random Forest", rf_pipeline, table, threshold=0.25)

    evaluate_model("Random Forest with SMOTE", rf_pipeline_with_smote, table, threshold=0.25)

    evaluate_model("Random Forest with SMOTE and PCA", rf_pipeline_with_smote_and_pca, table, threshold=0.25)

    evaluate_model("XGBoost", xgb_pipeline, table, threshold=0.25)

    evaluate_model("XGBoost with PCA", xgb_pipeline_with_pca, table, threshold=0.25)

    

if __name__ == "__main__":
    main()
