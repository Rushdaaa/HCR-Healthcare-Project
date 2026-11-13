
# Healthcare-Focused Human-Centric Requirements Elicitation Tool

ENGR 5510 – Foundations of Software Engineering  
Applied Project | Group 5 | Ontario Tech University

## Project Overview

This project extends an existing voice-driven requirements elicitation tool for safety-critical systems, with a focus on healthcare-specific human-centric requirements (HCRs).

The original prototype was developed as part of an NSERC Undergraduate Student Research Award (USRA) project and is described in the paper:

**A Voice-Driven Requirements Elicitation Tool with Real-Time Classification & Human-Centric Overlay: Proposed for Safety-Critical Systems**

The original research repository is available at:
https://github.com/Rushdaaa/ResearchTool

## Project Objectives

The group project focuses on two primary enhancements:

1. Refining the existing human-centric requirements taxonomy through literature-informed definitions and healthcare-specific considerations.
2. Evaluating and adapting the human-centric requirements classifier for the healthcare domain.

The project includes comparative model evaluation, threshold optimization, integration into the existing tool, and software testing.

## System Architecture

The existing tool implements the following pipeline:

1. Live speech-to-text transcription using AssemblyAI.
2. Clause-level requirements segmentation.
3. Functional/non-functional classification using DistilBERT.
4. Binary human-centric requirements detection using Sentence-BERT embeddings and Logistic Regression.
5. Multi-label HCR subcategory classification using a Random Forest classifier.
6. Real-time visualization through a Gradio interface.

The HCR gate determines whether the subcategory classifier is activated.

### Human-Centric Requirements Categories

| Tag | Category |
|-----|----------|
| AC | Accessibility |
| US | Usability & Learnability |
| FA | Fairness & Non-Discrimination |
| EX | Transparency & Explainability |
| TR | Trust & Accountability |
| WB | Well-being & Safety |
| IN | Inclusivity & Cultural Sensitivity |

## Repository Structure

```text
code/                  Core pipeline, classifiers, training and evaluation
datasets/              Original research datasets
datasets/healthcare/   Shared healthcare datasets and split documentation
models/                Original and adapted trained models
results/               Experimental results and evaluation outputs
tests/                 Software unit and integration tests
docs/                  Project documentation
cleanup/               Original dataset preprocessing scripts
data/                  Local application project/session data
tool_interface.py      Gradio application entry point
requirements.txt       Python dependencies
```

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Git LFS
- AssemblyAI API key (required for live transcription)

### 1. Clone the Repository

```bash
git lfs install
git clone https://github.com/Rushdaaa/HCR-Healthcare-Project.git
cd HCR-Healthcare-Project
git lfs pull
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3.11 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The initial setup has been tested using Python 3.11.5 on Windows.

### 4. Configure AssemblyAI

Copy `code/utilities/.env.example` to `code/utilities/.env`.

Replace the placeholder with your own AssemblyAI API key:

```dotenv
ASSEMBLYAI_API_KEY=your_api_key_here
```

Do not commit the actual `.env` file or API credentials.

An AssemblyAI API key is not required for standalone model training or evaluation that does not use live transcription.

## Running the Tool

From the repository root:

```bash
python tool_interface.py
```

Open the local URL displayed in the terminal to access the Gradio interface.

Create a project, open a session, and start recording to capture and classify spoken requirements.

## Baseline Verification

Run the existing classification smoke test:

```bash
python code/test_pipeline.py
```

This verifies that the original classifiers can load and generate predictions.

The original model configuration is:

- HCR gate threshold: 0.53
- HCR subcategory threshold: 0.65

These settings are defined in `code/config.py`.

## Healthcare Datasets

The shared healthcare datasets are located in `datasets/healthcare/`.

| Dataset | Purpose |
|---------|---------|
| cchit_train.csv | Healthcare training requirements |
| cchit_validation.csv | Model and threshold selection |
| cchit_test.csv | Held-out healthcare evaluation |
| combined_train.csv | Combined healthcare and original synthetic HCR training data |
| synthetic_hcr.csv | Original synthetic HCR training subset |
| supplemental_synthetic_test.xlsx | Supplemental evaluation of underrepresented HCR categories |

Additional files document dataset splitting, label distributions, duplicate removal, and reproducibility.

Validation and test requirements must remain separate from model training. Supplemental test requirements must not be used to generate training examples.

## Experimental Evaluation

The primary subcategory classification experiments are:

| Experiment | Model | Subcategory Threshold |
|------------|-------|-----------------------|
| A | Original generalized classifier | Original (0.65) |
| B | Original generalized classifier | Validation-optimized |
| C | Healthcare-adapted classifier | Original (0.65) |
| D | Healthcare-adapted classifier | Validation-optimized |

The experiments use shared evaluation datasets and category-level precision, recall and F1-score to support consistent comparison.

The HCR gate and integrated classification pipeline are also evaluated separately.

## Development and Collaboration

Group members should use separate development branches for their contributions and merge completed changes into `main` after review.

Original datasets and trained models should be preserved to support baseline comparisons.

New training datasets, adapted models, evaluation scripts and experimental results should be clearly identified and documented.

## Project Status

This repository contains the working original prototype and the shared foundation for the healthcare-focused group enhancements.

Healthcare model adaptation, comparative evaluation, integration and testing are in progress.

## Acknowledgements

The original voice-driven requirements elicitation prototype was developed through an NSERC USRA research project at Ontario Tech University.

This repository extends that work for the ENGR 5510 Applied Project.
