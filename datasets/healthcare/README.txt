Healthcare HCR split, 2026-11-12
Source: CCHIT_artifacts_V1.1 (2).xlsx
SHA256: 305b14aa0f8d7b60cf27ea9e44ae3f2b4ecf76519d5913a983b733ffa11bd598
Seed: 42. Original CCHIT only for validation/test. All 553 synthetic rows are training only.
Exact normalized duplicate CCHIT texts removed (lowest ID retained); 6 excluded.
Character TF-IDF cosine >= 0.90 groups kept together; prior scenario matches and CCHIT groups similar to synthetic rows assigned to training. This is a heuristic, not proof of no semantic leakage.
Target 64/16/20; achieved [751, 188, 235]. Label-aware group allocation; no model predictions used.
Use combined_train.csv for adapted training, cchit_validation.csv for threshold selection, cchit_test.csv for final evaluation. Do not train or tune on test.
Labels unchanged from Natalia's revised workbook. AC and FA have zero CCHIT positives; report per-label support and undefined positive-class recall/F1, and macro-F1 over supported labels (US, EX, TR, WB, IN) explicitly. If also reporting seven-label macro with zero_division=0, label it clearly. IN and EX have very low support.
Review test labels independently before final evaluation; freeze any corrections before viewing model predictions. Do not select thresholds on test.
