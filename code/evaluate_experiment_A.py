
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from evaluate_healthcare_threshold import (
    TAGS,
    EMBEDDING_MODEL,
    load_original_model,
    predict_hcr_probabilities,
    calculate_metrics,
)

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE.parent / "results" / "subcategory" / "A"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
# Experiment A uses the original model and fixed threshold.
THRESHOLD = 0.65

DATASETS = {
    "cchit": {
        "path": HERE.parent / "datasets" / "healthcare" / "cchit_test.csv",
        "primary_tags": ["US", "EX", "TR", "WB"],
    },
    "synthetic": {
       "path": HERE.parent / "datasets" / "healthcare" / "supplemental_synthetic_test.xlsx",
        "primary_tags": ["AC", "FA", "IN"],
    },
}


def load_dataset(path):
    if path.suffix == ".xlsx":
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    required = ["content"] + TAGS

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")

    if df[required].isna().any().any():
        raise ValueError(f"Missing values in {path.name}")

    if not df[TAGS].isin([0, 1]).all().all():
        raise ValueError(f"Invalid labels in {path.name}")

    if df["content"].astype(str).str.strip().eq("").any():
        raise ValueError(f"Empty requirement text in {path.name}")

    return df


def evaluate_dataset(name, config, model, encoder):
    df = load_dataset(config["path"])

    texts = df["content"].astype(str).tolist()
    y_true = df[TAGS].to_numpy(dtype=int)

    probabilities = predict_hcr_probabilities(
        model, encoder, texts
    )

    predictions = (probabilities >= THRESHOLD).astype(int)

    # Individual metrics for all seven HCR categories.
    metrics = calculate_metrics(
        y_true, probabilities, THRESHOLD
    )

    metrics.insert(0, "Experiment", "A")
    metrics.insert(1, "Dataset", name)
    metrics.insert(2, "Threshold", THRESHOLD)

    metrics.to_csv(
        RESULTS_DIR / f"experiment_A_{name}_metrics.csv",
        index=False
    )

    # Primary macro metrics for the agreed categories.
    primary = metrics[
        metrics["Tag"].isin(config["primary_tags"])
    ]

    macro = primary[["Precision", "Recall", "F1"]].mean()

    summary = pd.DataFrame([{
        "Experiment": "A",
        "Dataset": name,
        "Threshold": THRESHOLD,
        "Primary_Tags": ",".join(config["primary_tags"]),
        "Macro_Precision": macro["Precision"],
        "Macro_Recall": macro["Recall"],
        "Macro_F1": macro["F1"],
        "Samples": len(df),
    }])

    summary.to_csv(
        RESULTS_DIR / f"experiment_A_{name}_summary.csv",
        index=False
    )

    # Preserve IDs, true labels, probabilities and predictions.
    output = df.copy()

    for i, tag in enumerate(TAGS):
        output[f"{tag}_probability"] = probabilities[:, i]
        output[f"{tag}_predicted"] = predictions[:, i]

    output["Experiment"] = "A"
    output["Threshold"] = THRESHOLD

    output.to_csv(
        RESULTS_DIR / f"experiment_A_{name}_predictions.csv",
        index=False
    )

    print(f"\nDataset: {name}")
    print(f"Samples: {len(df)}")
    print(f"Primary tags: {config['primary_tags']}")
    print(f"Primary Macro-F1: {macro['F1']:.6f}")
    print(metrics.to_string(index=False))


def main():
    model = load_original_model()
    encoder = SentenceTransformer(EMBEDDING_MODEL)

    for name, config in DATASETS.items():
        evaluate_dataset(name, config, model, encoder)

    print("\nExperiment A results saved successfully.")


if __name__ == "__main__":
    main()
