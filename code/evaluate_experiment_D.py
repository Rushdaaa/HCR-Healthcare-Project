
# Experiment D: Healthcare-adapted model with validation-selected threshold
# Use Natalia's saved model without retraining.

from pathlib import Path

import numpy as np

import pandas as pd
from sentence_transformers import SentenceTransformer

from evaluate_experiment_C import (
    load_adapted_model,
    evaluate_dataset,
    DATASET_DIR,
    RESULTS_DIR,
    CCHIT_PRIMARY_TAGS,
    SYNTHETIC_PRIMARY_TAGS,
)
from evaluate_healthcare_threshold import (
    TAGS,
    EMBEDDING_MODEL,
    predict_hcr_probabilities,
    calculate_metrics,
    load_healthcare_data,
    select_best_threshold,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

D_RESULTS_DIR = ROOT / "results" / "subcategory" / "D"
VALIDATION_PATH = ROOT / "datasets" / "healthcare" / "cchit_validation.csv"



def select_d_threshold(model, encoder):
    """Select threshold using CCHIT validation only."""
    val_df, val_texts, y_val = load_healthcare_data(VALIDATION_PATH)

    val_probs = predict_hcr_probabilities(
        model, encoder, val_texts
    )

    best_threshold, validation_results = select_best_threshold(
        y_val, val_probs
    )

    return best_threshold, validation_results



def evaluate_d_dataset(model, encoder, df, texts, y_true, name, primary_tags, threshold):
    """Evaluate Natalia's fixed model using the validation-selected threshold."""
    probabilities = predict_hcr_probabilities(model, encoder, texts)
    metrics = calculate_metrics(y_true, probabilities, threshold)

    primary_metrics = metrics[metrics["Tag"].isin(primary_tags)]
    macro = primary_metrics[["Precision", "Recall", "F1"]].mean()

    summary = pd.DataFrame([{
        "Experiment": "D",
        "Dataset": name,
        "Threshold": threshold,
        "Primary_Tags": ",".join(primary_tags),
        "Macro_Precision": macro["Precision"],
        "Macro_Recall": macro["Recall"],
        "Macro_F1": macro["F1"],
        "Samples": len(df),
    }])

    return probabilities, metrics, summary




def main():
    # Load Natalia's saved model without retraining.
    model = load_adapted_model()
    encoder = SentenceTransformer(EMBEDDING_MODEL)

    # Select the threshold using CCHIT validation only.
    best_threshold, validation_results = select_d_threshold(
        model, encoder
    )

    D_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    validation_results.to_csv(
        D_RESULTS_DIR / "experiment_D_validation_thresholds.csv",
        index=False
    )

    print(f"Experiment D selected threshold: {best_threshold:.2f}")

    # Keep the two test datasets separate.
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

        probabilities, metrics, summary = evaluate_d_dataset(
            model, encoder, df, texts, y_true,
            name, config["primary_tags"], best_threshold
        )

        all_summaries.append(summary)

        metrics.to_csv(
            D_RESULTS_DIR / f"experiment_D_{name}_metrics.csv",
            index=False
        )


        predictions = df.copy()

        for i, tag in enumerate(TAGS):
            predictions[f"{tag}_probability"] = probabilities[:, i]
            predictions[f"{tag}_predicted"] = (
                probabilities[:, i] >= best_threshold
            ).astype(int)

        predictions["Experiment"] = "D"
        predictions["Threshold"] = best_threshold

        predictions.to_csv(
            D_RESULTS_DIR / f"experiment_D_{name}_predictions.csv",
            index=False
        )



    final_summary = pd.concat(all_summaries, ignore_index=True)

    final_summary.to_csv(
        D_RESULTS_DIR / "experiment_D_summary.csv",
        index=False
    )

    print("\nExperiment D — Final Summary")
    print(final_summary.to_string(index=False))
    print("\nExperiment D results saved successfully.")



if __name__ == "__main__":
    main()