
# Healthcare HCR Threshold Evaluation
# Experiment B: Original saved model with validation-selected threshold

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics import precision_recall_fscore_support

# Project paths
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE.parent / "results" / "subcategory" / "B"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = HERE.parent / "models" / "hcr_model.pkl"

# HCR categories (original model order)
TAGS = ["AC", "US", "FA", "EX", "TR", "WB", "IN"]

# Categories used for the primary macro-F1 metric
# Update only after the team confirms the final label coverage
PRIMARY_METRIC_TAGS = ["US", "EX", "TR", "WB"]

# Threshold settings
ORIGINAL_THRESHOLD = 0.65
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)

# Sentence-BERT model used by the original classifier
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

def load_original_model():
    """Load the original HCR subcategory classifier."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def predict_hcr_probabilities(model, encoder, texts):
    """Return probabilities for the seven HCR categories."""
    embeddings = encoder.encode(
        list(texts),
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    if len(model.estimators_) != len(TAGS):
        raise ValueError("Model output count does not match HCR tags.")

    probabilities = []

    for estimator in model.estimators_:
        classes = list(estimator.classes_)

        if 1 in classes:
            positive_index = classes.index(1)
            positive_probs = estimator.predict_proba(embeddings)[:, positive_index]
        else:
            positive_probs = np.zeros(len(embeddings))

        probabilities.append(positive_probs)

    return np.column_stack(probabilities)


def calculate_metrics(y_true, probabilities, threshold):
    """Calculate per-category and macro-average evaluation metrics."""

    predictions = (probabilities >= threshold).astype(int)
    results = []

    for i, tag in enumerate(TAGS):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true[:, i],
            predictions[:, i],
            average="binary",
            zero_division=0
        )

        results.append({
            "Tag": tag,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Actual_Positive": int(y_true[:, i].sum()),
            "Predicted_Positive": int(predictions[:, i].sum())
        })

    df = pd.DataFrame(results)

    df.loc[len(df)] = {
        "Tag": "Macro avg",
        "Precision": df["Precision"].mean(),
        "Recall": df["Recall"].mean(),
        "F1": df["F1"].mean(),
        "Actual_Positive": df["Actual_Positive"].sum(),
        "Predicted_Positive": df["Predicted_Positive"].sum()
    }

    return df

def select_best_threshold(y_val, val_probabilities):
    """Select the best threshold using validation macro-F1 only."""

    results = []

    for threshold in THRESHOLDS:
        metrics = calculate_metrics(
            y_val,
            val_probabilities,
            float(threshold)
        )

        primary_metrics = metrics[metrics["Tag"].isin(PRIMARY_METRIC_TAGS)]

        macro = primary_metrics[["Precision", "Recall", "F1"]].mean()

        results.append({
            "Threshold": float(threshold),
            "Macro_Precision": macro["Precision"],
            "Macro_Recall": macro["Recall"],
            "Macro_F1": macro["F1"]
        })

    results_df = pd.DataFrame(results)

    # Highest validation macro-F1 wins.
    # If tied, prefer the higher threshold.
    best = results_df.sort_values(
        ["Macro_F1", "Threshold"],
        ascending=[False, False]
    ).iloc[0]

    best_threshold = float(best["Threshold"])

    return best_threshold, results_df

def load_healthcare_data(file_path):
    """Load and validate a healthcare evaluation dataset."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = ["content"] + TAGS

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if df[required_columns].isna().any().any():
        raise ValueError("Missing requirement texts or labels.")

    if not df[TAGS].isin([0, 1]).all().all():
        raise ValueError("HCR labels must be 0 or 1.")

    if df["content"].astype(str).str.strip().eq("").any():
        raise ValueError("Blank requirement text detected.")

    texts = df["content"].astype(str).tolist()
    labels = df[TAGS].to_numpy(dtype=int)

    return df, texts, labels

def main():
    # Shared healthcare datasets from Rushda
    validation_path = HERE.parent / "datasets" / "healthcare" / "cchit_validation.csv"
    test_path = HERE.parent / "datasets" / "healthcare" / "cchit_test.csv"
    # Load validation and test data
    val_df, val_texts, y_val = load_healthcare_data(validation_path)
    test_df, test_texts, y_test = load_healthcare_data(test_path)

    # Load original saved model and embedding encoder
    model = load_original_model()
    encoder = SentenceTransformer(EMBEDDING_MODEL)

    # Generate probabilities using the original model
    val_probs = predict_hcr_probabilities(model, encoder, val_texts)
    test_probs = predict_hcr_probabilities(model, encoder, test_texts)

    # Select threshold on validation data ONLY
    best_threshold, validation_results = select_best_threshold(
        y_val, val_probs
    )

    validation_results.to_csv(
       RESULTS_DIR / "healthcare_validation_thresholds.csv",
        index=False
    )

    # Evaluate both thresholds on the fixed test set
    baseline_metrics = calculate_metrics(
        y_test, test_probs, ORIGINAL_THRESHOLD
    )
    selected_metrics = calculate_metrics(
        y_test, test_probs, best_threshold
    )

    baseline_metrics.insert(0, "Threshold_Type", "Original_0.65")
    selected_metrics.insert(0, "Threshold_Type", "Validation_Selected")

    final_metrics = pd.concat(
        [baseline_metrics, selected_metrics],
        ignore_index=True
    )

    # Primary test macro-F1 across the agreed categories
    primary_test = final_metrics[
        final_metrics["Tag"].isin(PRIMARY_METRIC_TAGS)
    ]

    primary_summary = (
        primary_test
        .groupby("Threshold_Type")[["Precision", "Recall", "F1"]]
        .mean()
        .reset_index()
    )

    primary_summary.to_csv(
        RESULTS_DIR / "healthcare_primary_test_metrics.csv",
        index=False
    )

    print("\nPrimary test metrics (US, EX, TR, WB):")
    print(primary_summary.to_string(index=False))

    final_metrics.to_csv(
        RESULTS_DIR / "healthcare_test_metrics.csv",
        index=False
    )

    print(f"Selected healthcare threshold: {best_threshold:.2f}")
    print("\nHealthcare test results:")
    print(final_metrics.to_string(index=False))


if __name__ == "__main__":
    main()
