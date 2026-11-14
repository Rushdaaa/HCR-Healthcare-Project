
# Experiment C: Healthcare-adapted HCR model, fixed threshold 0.65
# Evaluate the saved model without retraining it.

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from evaluate_healthcare_threshold import (
    TAGS,
    EMBEDDING_MODEL,
    predict_hcr_probabilities,
    calculate_metrics,
    load_healthcare_data,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

MODEL_PATH = ROOT / "models" / "health_requirements_model.pkl"
DATASET_DIR = ROOT / "datasets" / "healthcare"
RESULTS_DIR = ROOT / "results" / "subcategory" / "C"

FIXED_THRESHOLD = 0.65
CCHIT_PRIMARY_TAGS = ["US", "EX", "TR", "WB"]
SYNTHETIC_PRIMARY_TAGS = ["AC", "FA", "IN"]



def load_adapted_model():
    """Load Natalia's saved model without retraining."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Adapted model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    if len(model.estimators_) != len(TAGS):
        raise ValueError("Adapted model must have exactly 7 outputs.")

    return model



def evaluate_dataset(model, encoder, df, texts, y_true, name, primary_tags):
    """Evaluate the fixed adapted model on one test dataset."""
    probabilities = predict_hcr_probabilities(model, encoder, texts)
    metrics = calculate_metrics(y_true, probabilities, FIXED_THRESHOLD)

    primary_metrics = metrics[metrics["Tag"].isin(primary_tags)]
    macro = primary_metrics[["Precision", "Recall", "F1"]].mean()

    summary = pd.DataFrame([{
        "Experiment": "C",
        "Dataset": name,
        "Threshold": FIXED_THRESHOLD,
        "Primary_Tags": ",".join(primary_tags),
        "Macro_Precision": macro["Precision"],
        "Macro_Recall": macro["Recall"],
        "Macro_F1": macro["F1"],
        "Samples": len(df),
    }])

    return probabilities, metrics, summary



def main():
    # Keep Natalia's trained model fixed; do not retrain.
    model = load_adapted_model()
    encoder = SentenceTransformer(EMBEDDING_MODEL)

    # Standardized test datasets shared across A–D.
    datasets = {
        "cchit": {
            "path": DATASET_DIR / "cchit_test.csv",
            "primary_tags": CCHIT_PRIMARY_TAGS,
        },
        "synthetic": {
            "path": DATASET_DIR / "supplemental_synthetic_test.xlsx",
            "primary_tags": SYNTHETIC_PRIMARY_TAGS,
        },
    }



    # Create a separate output folder for Experiment C.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_summaries = []

    for name, config in datasets.items():
        path = config["path"]

        if path.suffix == ".xlsx":
            df = pd.read_excel(path)
            required_columns = ["content"] + TAGS
            missing = [col for col in required_columns if col not in df.columns]
            if missing:
                raise ValueError(f"Missing columns in {path.name}: {missing}")
            if df[required_columns].isna().any().any():
                raise ValueError(f"Missing values in {path.name}")
            if not df["content"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
                raise ValueError(f"Invalid requirement text in {path.name}")
            if not df[TAGS].isin([0, 1]).all().all():
                raise ValueError(f"Invalid tag values in {path.name}")
            texts = df["content"].tolist()
            y_true = df[TAGS].to_numpy(dtype=int)
        else:
            df, texts, y_true = load_healthcare_data(path)

        probabilities, metrics, summary = evaluate_dataset(
            model, encoder, df, texts, y_true, name, config["primary_tags"]
        )

        all_summaries.append(summary)

        metrics.to_csv(
            RESULTS_DIR / f"experiment_C_{name}_metrics.csv",
            index=False
        )


        predictions = df.copy()

        for i, tag in enumerate(TAGS):
            predictions[f"{tag}_probability"] = probabilities[:, i]
            predictions[f"{tag}_predicted"] = (
                probabilities[:, i] >= FIXED_THRESHOLD
            ).astype(int)

        predictions["Experiment"] = "C"
        predictions["Threshold"] = FIXED_THRESHOLD

        predictions.to_csv(
            RESULTS_DIR / f"experiment_C_{name}_predictions.csv",
            index=False
        )



    final_summary = pd.concat(all_summaries, ignore_index=True)

    final_summary.to_csv(
        RESULTS_DIR / "experiment_C_summary.csv",
        index=False
    )

    print("\nExperiment C — Final Summary")
    print(final_summary.to_string(index=False))
    print("\nExperiment C results saved successfully.")


if __name__ == "__main__":
    main()