import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MLFLOW_EXPERIMENT_NAME, MODEL_PATH, MODELS_DIR, RAW_DATA_PATH, RANDOM_STATE, TARGET_COLUMN
from src.data import clean_dataset, download_dataset
from src.evaluate import classification_metrics
from src.utils import ensure_directories

def build_preprocessor(X: pd.DataFrame):
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["int64", "float64"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ])

def generate_eda_plots(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    plt.figure(figsize=(6, 4))
    sns.countplot(x=TARGET_COLUMN, data=df)
    plt.title("Class Balance")
    p1 = output_dir / "class_balance.png"
    plt.tight_layout()
    plt.savefig(p1)
    plt.close()
    paths.append(p1)

    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if TARGET_COLUMN in numeric_cols:
        numeric_cols.remove(TARGET_COLUMN)

    if numeric_cols:
        df[numeric_cols].hist(figsize=(14, 10), bins=15)
        plt.suptitle("Feature Histograms")
        p2 = output_dir / "histograms.png"
        plt.tight_layout()
        plt.savefig(p2)
        plt.close()
        paths.append(p2)

        plt.figure(figsize=(10, 8))
        corr = df[numeric_cols + [TARGET_COLUMN]].corr()
        sns.heatmap(corr, annot=False, cmap="coolwarm")
        plt.title("Correlation Heatmap")
        p3 = output_dir / "correlation_heatmap.png"
        plt.tight_layout()
        plt.savefig(p3)
        plt.close()
        paths.append(p3)

    return paths

def run_experiment(model_name, estimator, X_train, y_train, X_test, y_test, preprocessor):
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "roc_auc"]

    with mlflow.start_run(run_name=model_name):
        cv_results = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=scoring, return_train_score=False
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        metrics = classification_metrics(y_test, y_pred, y_proba)

        mlflow.log_param("model_name", model_name)
        for key, value in estimator.get_params().items():
            mlflow.log_param(f"model__{key}", value)

        for score_name in scoring:
            mlflow.log_metric(f"cv_mean_{score_name}", cv_results[f"test_{score_name}"].mean())

        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        ensure_directories([MODELS_DIR])
        plot_dir = MODELS_DIR / "plots" / model_name
        plot_dir.mkdir(parents=True, exist_ok=True)

        fig1, ax1 = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax1)
        cm_path = plot_dir / "confusion_matrix.png"
        fig1.tight_layout()
        fig1.savefig(cm_path)
        plt.close(fig1)

        fig2, ax2 = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax2)
        roc_path = plot_dir / "roc_curve.png"
        fig2.tight_layout()
        fig2.savefig(roc_path)
        plt.close(fig2)

        mlflow.log_artifact(str(cm_path))
        mlflow.log_artifact(str(roc_path))
        mlflow.sklearn.log_model(pipeline, artifact_path=model_name)

        return pipeline, metrics

def main():
    if not RAW_DATA_PATH.exists():
        df = download_dataset()
    else:
        df = pd.read_csv(RAW_DATA_PATH)

    df = clean_dataset(df)

    ensure_directories([MODELS_DIR])
    eda_dir = MODELS_DIR / "eda"
    eda_plots = generate_eda_plots(df, eda_dir)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor(X_train)

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_split=4, random_state=RANDOM_STATE
        ),
    }

    best_pipeline = None
    best_name = None
    best_roc_auc = -1
    summary = {}

    for model_name, estimator in models.items():
        pipeline, metrics = run_experiment(
            model_name, estimator, X_train, y_train, X_test, y_test, preprocessor
        )
        summary[model_name] = metrics
        if metrics["roc_auc"] > best_roc_auc:
            best_roc_auc = metrics["roc_auc"]
            best_pipeline = pipeline
            best_name = model_name

    joblib.dump(best_pipeline, MODEL_PATH)

    summary_path = MODELS_DIR / "metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "results": summary}, f, indent=2)

    for plot_path in eda_plots:
        if plot_path.exists():
            mlflow.log_artifact(str(plot_path))

if __name__ == "__main__":
    main()
