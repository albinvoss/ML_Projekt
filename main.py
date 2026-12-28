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
OBSERVATION_WINDOW = pd.Timedelta(hours=24)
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
    activity = pd.read_csv(data_dir / "Activity.csv", parse_dates=["date"])

    for name, table in [
        ("Physiology", physiology),
        ("Labels", labels),
        ("Demographics", demographics),
        ("Activity", activity),
    ]:
        print(f"\nMissing values in {name}")
        print(table.isna().sum())

    # Keep demographics for patients who have activity records only.
    measurements = physiology.merge(demographics, on="patient_id", how="outer")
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


"""def build_prediction_table(measurements, labels, activity=None):"""
"""At midnight, use the past 24 hours to predict alerts in the next 24 hours."""
"""keys = ["patient_id", "date"]
    events = measurements[keys]
    if activity is not None:
        events = pd.concat([events, activity[keys]], ignore_index=True)

    # Use each patient's first and last recorded days as the available date range.
    bounds = events.groupby("patient_id")["date"].agg(["min", "max"]).dropna()
    schedule = []
    for patient_id, period in bounds.iterrows():
        first = period["min"].normalize() + OBSERVATION_WINDOW
        last = period["max"].normalize()
        for midnight in pd.date_range(first, last, freq=PREDICTION_WINDOW):
            schedule.append((patient_id, midnight))

    table = pd.DataFrame(schedule, columns=keys)
    table["date"] = pd.to_datetime(table["date"])
    demographics = measurements[["patient_id", "age", "sex"]].drop_duplicates("patient_id")
    table = table.merge(demographics, on="patient_id", how="left")

    # Assign readings to the following midnight. Empty days keep NaN features.
    daily = measurements.assign(date=measurements["date"].dt.normalize() + OBSERVATION_WINDOW)
    for device, feature in DEVICE_FEATURES.items():
        values = daily.loc[daily["device_type"] == device].groupby(keys)["value"]
        stats = pd.DataFrame({
            f"{feature}_mean": values.mean(),
            f"{feature}_std": values.std(ddof=0),
        })
        table = table.join(stats, on=keys)

    # An alert at midnight belongs to the prediction issued at that midnight.
    outcomes = labels.assign(date=labels["date"].dt.normalize())
    alert_days = pd.MultiIndex.from_frame(outcomes[keys])
    table[TARGET] = pd.MultiIndex.from_frame(table[keys]).isin(alert_days).astype(int)
    return table"""


def build_prediction_table(measurements, labels, activity=None):
    """At midnight, use the past 24 hours to predict alerts in the next 24 hours."""

    keys = ["patient_id", "date"]

    events = measurements[keys]
    if activity is not None:
        events = pd.concat([events, activity[keys]], ignore_index=True)

    # Generate one prediction at midnight each day.
    bounds = events.groupby("patient_id")["date"].agg(["min", "max"]).dropna()

    schedule = []
    for patient_id, period in bounds.iterrows():
        first = (period["min"] + OBSERVATION_WINDOW).ceil("D")
        last = period["max"].normalize()

        for prediction_time in pd.date_range(first, last, freq="24h"):
            schedule.append((patient_id, prediction_time))

    table = pd.DataFrame(schedule, columns=keys)
    table["date"] = pd.to_datetime(table["date"])

    demographics = (
        measurements[["patient_id", "age", "sex"]]
        .drop_duplicates("patient_id")
    )
    table = table.merge(demographics, on="patient_id", how="left")

    # Calculate features using only measurements in the preceding 24 hours.
    feature_rows = []

    for row in table.itertuples(index=False):
        patient_data = measurements[
            measurements["patient_id"] == row.patient_id
        ]

        past = patient_data[
            (patient_data["date"] > row.date - OBSERVATION_WINDOW)
            & (patient_data["date"] <= row.date)
        ]

        features = {}

        for device, feature in DEVICE_FEATURES.items():
            values = past.loc[
                past["device_type"] == device, "value"
            ].dropna()

            features[f"{feature}_mean"] = values.mean()
            features[f"{feature}_std"] = values.std(ddof=0)

        feature_rows.append(features)

    feature_table = pd.DataFrame(feature_rows, index=table.index)
    table = pd.concat([table, feature_table], axis=1)

    # Label positive if an alert occurs in the following 24 hours.
    alert_dates = labels.groupby("patient_id")["date"].apply(list).to_dict()

    table[TARGET] = [
        int(any(
            prediction_time < alert_date <= prediction_time + PREDICTION_WINDOW
            for alert_date in alert_dates.get(patient_id, [])
        ))
        for patient_id, prediction_time in zip(table["patient_id"], table["date"])
    ]

    return table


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
    table = build_prediction_table(measurements, labels, activity)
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
