
# Freight Rate Prediction Challenge

A machine learning solution for freight rate prediction using historical shipment and market data. This project uses CatBoost regression with a log-transformed target to predict freight rates.

## Project Overview

The objective is to build a model that predicts freight rates for upcoming shipments based on historical load information, route characteristics, equipment type, weight, distance, and other available features.

The final model was trained on the historical dataset and evaluated using a chronological holdout split to simulate real-world prediction on future shipments.

## Repository Structure

```text
spotter-freight-challenge/
│
├── prepare_data.py
├── train_model.py
├── train_log_target.py
├── train_final_model.py
├── generate_prediction.py
├── check_split.py
├── inspect_data.py
├── eda.py
├── visualize_eda.py
├── eval_errors.py
├── outliers.py
│
├── final_catboost_model.cbm
├── requirements.txt
├── score.py
├── README.md
│
└── data/                  # Assessment data (not included)
```

## Tech Stack

- Python 3.11
- CatBoost
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/Samarth-Singh-Rajput/spotter-freight-challenge.git
cd spotter-freight-challenge
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Dataset

The assessment-provided CSV files should be placed inside a directory named `data/`.

Expected files:

- `train-test.csv` – historical training data.
- `validation.csv` – unseen validation records.
- `validation-predictions-template.csv` – template for validation predictions.
- `december-chart-inputs.csv` – fixed December shipment inputs.

The assessment datasets are not included in this public repository.

## Data Preparation and Feature Engineering

The preprocessing pipeline includes:

- Date parsing and extraction of temporal features.
- Handling missing and invalid shipment weights.
- Handling missing market index values.
- Creation of route-based features using pickup and delivery locations.
- Extraction of year, month, day, day of week, day of year, and week of year.

Missing-value indicators are retained where relevant to preserve information about incomplete records.

## Model Development

CatBoost regression was selected because it handles nonlinear relationships and categorical features effectively.

The final model uses a log-transformed target to improve the treatment of the skewed freight-rate distribution.

### Training and validation strategy

A chronological holdout split was used to simulate predicting future shipments using historical information.

| Dataset | Period | Records |
|---|---|---:|
| Training | January–August 2025 | 38,477 |
| Holdout validation | September–October 2025 | 9,523 |

After model selection, the final model was trained using the complete historical training dataset.

### Validation Results

The final log-target CatBoost model achieved the following holdout performance:

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | $114.17 |
| Root Mean Squared Error (RMSE) | $635.74 |
| R² Score | 0.8265 |

MAE represents the average absolute prediction error, while RMSE gives greater weight to larger errors.

## Using the Trained Model

The trained model weights are included in the repository:

`final_catboost_model.cbm`

This allows predictions to be generated without retraining the model, provided the required assessment datasets are available.

### Generate Predictions

Run:

```bash
python generate_prediction.py
```

The script loads the trained CatBoost model and generates:

- `validation_predictions.csv` – predictions for all validation records.
- Updated `data/december-chart-inputs.csv` – December predictions in the required format.

### Run the Assessment Scorer

Install the required dependencies if you have not already:

```bash
python -m pip install -r requirements.txt
```

Run the scorer:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december-chart-inputs.csv
```

The scorer validates the prediction files and generates:

```text
scorer_results/candidate_december.png
```

The assessment scorer confirmed that all 12,000 validation predictions and all 31 December predictions passed its structural validation checks. Final validation accuracy is calculated by Spotter after submission.

## Limitations

- The December input file contains fewer features than the historical training data.
- Some market and shipment-related features available during training are unavailable in the December inputs.
- Predictions for the December scenario should therefore be interpreted in the context of the available input features.
- The model's error analysis indicates that high-rate shipments are more difficult to predict accurately because of their relatively low representation in the dataset.

## Assessment Deliverables

The following items are submitted separately from this repository:

1. `validation_predictions.csv`
2. PDF/DOCX report containing the methodology, validation results, analysis, and December prediction chart.
3. A 2–3 minute Loom walkthrough.

---

**Author:** Samarth Singh Rajput

**Project:** Spotter Freight Rate Prediction Challenge
