from pathlib import Path

from contextlib import redirect_stdout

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
from sklearn.metrics import classification_report, confusion_matrix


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
    Load the CSV files and attach demographics to the measurements.

    Returns:
        measurements (pd.DataFrame): Merged physiology and demographics data.
        labels (pd.DataFrame): Health alert labels.
        activity (pd.DataFrame): Activity data.
    """

    physiology = pd.read_csv(data_dir / "Physiology.csv", parse_dates=["date"])
    labels = pd.read_csv(data_dir / "Labels.csv", parse_dates=["date"])
    demographics = pd.read_csv(data_dir / "Demographics.csv")
    activity = pd.read_csv(data_dir / "Activity.csv", parse_dates=["date"])
    labels = labels[
    (labels["type"] != "Weight") &
    (labels["type"] != "Body temperature")
    ]


    # Keep demographics for patients who have activity records only.
    measurements = physiology.merge(demographics, on="patient_id", how="outer")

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
    through a bar chart.
    """

    counts = labels["type"].value_counts()

    plot_percentages(
        (counts / counts.sum() * 100).round(2),
        "Distribution of Health Alerts",
        "Percentage of Alerts",
        "Alert Type",
        height=5,
    )

def build_prediction_table(measurements, labels):
    """At midnight, use the past 24 hours to predict alerts in the next 24 hours."""

    keys = ["patient_id", "date"]

    events = measurements[keys]

    # Generate one prediction at midnight each day.
    bounds = events.groupby("patient_id")["date"].agg(["min", "max"]).dropna()

    schedule = []
    for patient_id, period in bounds.iterrows():
        first = (period["min"] + OBSERVATION_WINDOW).ceil("D")
        last = (period["max"] - PREDICTION_WINDOW).floor("D")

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

    print(f"Prediction dates    {table['date'].min():%d %b %Y} to {table['date'].max():%d %b %Y}")
    print("Each midnight, the previous 24 hours of readings inform a forecast for the next 24 hours.")
    print("A positive day means the patient had at least one alert during the forecast period.")
    missing = (table.isna().mean() * 100).sort_values(ascending=False)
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
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("pca", PCA(n_components=0.95)),
            ("classifier", RandomForestClassifier(
                random_state=RANDOM_STATE
            ))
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

def evaluate_model(pipeline, features, target, groups, train, test, threshold):
    x_train, y_train = features.iloc[train], target.iloc[train]
    scores = cross_validate(
        pipeline,
        x_train,
        y_train,
        groups=groups.iloc[train],
        cv=StratifiedGroupKFold(n_splits=5),
        scoring=["precision", "recall", "f1_macro"],
    )

    pipeline.fit(x_train, y_train)

    probabilities = pipeline.predict_proba(features.iloc[test])[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    actual = target.iloc[test]
    report = classification_report(actual, predictions, output_dict=True, zero_division=0)
    correct_negatives, false_alarms, missed, caught = confusion_matrix(
        actual, predictions, labels=[0, 1]
    ).ravel()
    return {
        "Precision": report["1"]["precision"],
        "Recall": report["1"]["recall"],
        "Alert F1": report["1"]["f1-score"],
        "Macro F1": report["macro avg"]["f1-score"],
        "Accuracy": report["accuracy"],
        "Caught": caught,
        "Missed": missed,
        "False alarms": false_alarms,
        "Correct negatives": correct_negatives,
        "CV precision": scores["test_precision"].mean(),
        "CV recall": scores["test_recall"].mean(),
        "CV macro F1": scores["test_f1_macro"].mean(),
    }

def print_comparison(title, results, columns):
    print(f"\n{title}")
    print("-" * len(title))
    print(results[columns].to_string(float_format="{:.1%}".format))

def add_activity_features(table, activity):
    activity = activity.copy()

    # Assign events to the corresponding prediction time.
    activity["prediction_time"] = (
        (activity["date"] - pd.Timedelta(nanoseconds=1))
        .dt.normalize() + pd.Timedelta(days=1)
    )

    # Identify nighttime activity.
    activity["at_night"] = (
        activity["date"].dt.hour < 6
    ).astype(int)

    # Count events for each patient, day and location.
    counts = (
        activity.groupby([
            "patient_id",
            "prediction_time",
            "location_name"
        ])
        .size()
        .unstack(fill_value=0)
    )

    # Rename the location columns.
    counts.columns = [
        f"activity_{location.lower().replace(' ', '_')}_count"
        for location in counts.columns
    ]

    # Calculate total and nighttime activity.
    summary = activity.groupby([
        "patient_id", "prediction_time"
    ]).agg(
        activity_total_count=("location_name", "size"),
        activity_night_count=("at_night", "sum")
    )

    activity_features = counts.join(summary).reset_index()

    activity_features = activity_features.rename(
        columns={"prediction_time": "date"}
    )

    # Add activity features to the prediction table.
    return table.merge(
        activity_features,
        on=["patient_id", "date"],
        how="left",
        validate="one_to_one"
    )

def main():
    print("Starting analysis...")
    results_path = Path(__file__).resolve().with_name("test_results.txt")
    with results_path.open("w", encoding="utf-8", buffering=1) as output, redirect_stdout(output):
        print("HEALTH ALERT PREDICTION REPORT")
        print("==============================")
        run_analysis()
    print("Results writen to:", results_path)
    print("Finished successfully!")

def run_analysis():
    measurements, labels, activity = load_data(DATA_DIR)
    show_alert_distribution(labels)
    table = build_prediction_table(measurements, labels)  # Add activity later.
    show_prediction_summary(table)

    features = table.drop(columns=["patient_id", "date", TARGET])
    features["age"] = features["age"].map(AGE_CODES)
    features["sex"] = features["sex"].map(SEX_CODES)
    target = table[TARGET]
    groups = table["patient_id"]

    # Every model uses the same held-out patients.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train, test = next(splitter.split(features, target, groups))
    print("\nPatient split")
    print("-------------")
    for name, rows in [("Training", train), ("Test", test)]:
        alerts = target.iloc[rows]
        print(f"{name:<10} {groups.iloc[rows].nunique()} patients  {len(rows):>5,} patient-days  "
              f"{alerts.sum():>4,} alert days ({alerts.mean():.1%})")

    names = [
        "Logistic regression",
        "Logistic regression + SMOTE",
        "Logistic regression + SMOTE + PCA",
        "Random forest",
        "Random forest + SMOTE",
        "Random forest + SMOTE + PCA",
        "XGBoost",
        "XGBoost + PCA",
    ]
    threshold = 0.25
    results = {}
    for name, pipeline in zip(names, build_pipelines()):
        results[name] = evaluate_model(pipeline, features, target, groups, train, test, threshold)
    results = pd.DataFrame.from_dict(results, orient="index")

    print_comparison(
        f"Test scores on held-out patients at a {threshold:.0%} warning threshold",
        results, ["Precision", "Recall", "Alert F1", "Macro F1", "Accuracy"],
    )
    print("\nPrecision is the share of warnings followed by an alert.")
    print("Recall is the share of alert days the model caught.")
    print("Alert F1 combines precision and recall. Macro F1 averages F1 across both classes.")
    print("Accuracy counts all correct predictions, including days without alerts.")

    print_comparison(
        "Test outcomes in patient-days", results,
        ["Caught", "Missed", "False alarms", "Correct negatives"],
    )
    print("\nA false alarm is a warning on a day without an alert.")
    print("A correct negative is a day with neither a warning nor an alert.")

    print_comparison(
        "Cross-validation on training patients", results,
        ["CV precision", "CV recall", "CV macro F1"],
    )
    print("\nScores average five patient-grouped folds using each model's default decision rule.")

    # Create a separate feature set including activity.
    activity_table = add_activity_features(table, activity)

    activity_features = activity_table.drop(
        columns=["patient_id", "date", TARGET]
    )

    activity_features["age"] = activity_features["age"].map(AGE_CODES)
    activity_features["sex"] = activity_features["sex"].map(SEX_CODES)

    # Evaluate all models again, now including activity.
    activity_results = {}

    for name, pipeline in zip(names, build_pipelines()):
        activity_results[name] = evaluate_model(
            pipeline, activity_features, target,
            groups, train, test, threshold
        )

    activity_results = pd.DataFrame.from_dict(
        activity_results, orient="index"
    )

    print_comparison(
        "Test scores WITH activity",
        activity_results,
        ["Precision", "Recall", "Alert F1", "Macro F1", "Accuracy"]
    )

    print_comparison(
        "Cross-validation WITH activity",
        activity_results,
        ["CV precision", "CV recall", "CV macro F1"]
    )

    print_comparison(
    "Difference after adding activity",
    activity_results - results,
    ["Precision", "Recall", "Alert F1", "Macro F1", "Accuracy"]
    )

    




if __name__ == "__main__":
    main()
