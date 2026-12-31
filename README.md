# 🏦 RiskModel — Financial Risk Assessment System

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0-green?logo=flask&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-4.2-yellow)
![MLflow](https://img.shields.io/badge/MLflow-2.9-blue)
![License](https://img.shields.io/badge/License-MIT-red)

A production-ready **ensemble machine learning** platform for credit and financial risk scoring. Combines **XGBoost** and **LightGBM** via soft-voting ensemble, with **SHAP explainability**, **MLflow experiment tracking**, and a **Flask REST API** with a professional web dashboard.

---

## 📐 Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                          │
│   ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│   │  Web Browser  │  │  REST Client │  │  Batch Pipeline  │  │
│   └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘  │
└──────────┼─────────────────┼───────────────────┼────────────┘
           │                 │                   │
           ▼                 ▼                   ▼
┌──────────────────────────────────────────────────────────────┐
│                     FLASK API LAYER                          │
│   ┌────────────┐  ┌─────────────┐  ┌────────────────────┐   │
│   │  /api/predict│  │/api/batch   │  │  /api/model-info  │   │
│   │  /api/health │  │/api/history │  │  /api/auth/login   │   │
│   └──────┬───────┘  └─────┬──────┘  └────────┬──────────┘   │
└──────────┼────────────────┼───────────────────┼──────────────┘
           │                │                   │
           ▼                ▼                   ▼
┌──────────────────────────────────────────────────────────────┐
│                     ML ENGINE LAYER                          │
│   ┌────────────────┐  ┌──────────────┐  ┌───────────────┐   │
│   │  Preprocessing │  │   Ensemble   │  │     SHAP      │   │
│   │  & Feature Eng │  │  XGB + LGBM  │  │ Explainability│   │
│   └────────────────┘  └──────────────┘  └───────────────┘   │
└──────────────────────────────────────────────────────────────┘
           │                │                   │
           ▼                ▼                   ▼
┌──────────────────────────────────────────────────────────────┐
│                     DATA / STORAGE LAYER                     │
│   ┌──────────┐  ┌──────────────┐  ┌────────────────────┐    │
│   │  SQLite   │  │  Model PKLs  │  │   MLflow Server    │    │
│   │  Database │  │  (models/)   │  │   (Experiments)    │    │
│   └──────────┘  └──────────────┘  └────────────────────┘    │
└──────────────────────────────────────────────────────────────┘
```

---

## ✨ Features

- **Ensemble ML Model** — Soft-voting classifier combining XGBoost and LightGBM for robust predictions
- **Hyperparameter Tuning** — GridSearchCV-based optimization for both base models
- **SHAP Explainability** — Per-prediction feature contribution analysis with visual explanations
- **SMOTE Balancing** — Handles class imbalance in credit default datasets
- **Feature Engineering** — Automated derived feature creation (debt ratio, income-to-loan ratio, etc.)
- **MLflow Tracking** — Full experiment tracking with metrics, parameters, and artifacts
- **REST API** — Flask-based API with JWT authentication and comprehensive endpoints
- **Web Dashboard** — Professional dark-themed UI with risk gauges, charts, and prediction history
- **Batch Predictions** — Submit multiple applicants in one request
- **Docker Support** — Containerized deployment with Docker Compose

---

## 🛠 Tech Stack

| Category | Technology |
|----------|-----------|
| **ML Models** | XGBoost 2.0, LightGBM 4.2, scikit-learn 1.3 |
| **Explainability** | SHAP 0.44 |
| **Experiment Tracking** | MLflow 2.9 |
| **Backend** | Flask 3.0, Gunicorn |
| **Authentication** | PyJWT |
| **Data Processing** | Pandas, NumPy, imbalanced-learn |
| **Visualization** | Matplotlib, Seaborn, Chart.js |
| **Frontend** | Bootstrap 5.3, Jinja2 |
| **Containerization** | Docker, Docker Compose |
| **Database** | SQLite |
| **Testing** | pytest |

---

## 🚀 Installation

### Prerequisites
- Python 3.10+
- pip
- (Optional) Docker & Docker Compose

### Local Setup

```bash
# Clone the repository
git clone https://github.com/your-username/riskmodel.git
cd riskmodel

# Create and activate virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your settings

# Train the model
python train_model.py

# Run the application
python run.py
```

The application will be available at `http://localhost:5000`.

---

## 📡 API Documentation

### Health Check
```http
GET /api/health
```
**Response** `200 OK`
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Predict Risk
```http
POST /api/predict
Content-Type: application/json
Authorization: Bearer <token>
```
**Request Body**
```json
{
  "age": 35,
  "income": 65000,
  "employment_length": 8,
  "loan_amount": 15000,
  "interest_rate": 7.5,
  "credit_score": 720,
  "debt_to_income": 28,
  "debt_to_income_unit": "percent",
  "num_credit_lines": 5,
  "num_late_payments": 0,
  "loan_purpose": "home_improvement",
  "home_ownership": "mortgage",
  "annual_revenue": 65000,
  "monthly_expenses": 3200,
  "savings_balance": 12000
}
```
*Note on `debt_to_income` units:* The canonical internal representation is **percentage points** (e.g., `28` for 28%, `35` for 35%), matching `data/sample_credit_data.csv`. API clients should pass `"debt_to_income_unit": "percent"` (supported prototype range `0–100`, not a universal financial limit) or `"debt_to_income_unit": "fraction"` (range `0–1`, converted once to percentage points at the API boundary). For backward compatibility with legacy fractional clients, omitting `debt_to_income_unit` defaults explicitly to `"fraction"` (`0–1`) without guessing from magnitude.

**Response** `200 OK`
```json
{
  "risk_score": 0.15,
  "risk_level": "low",
  "default_probability": 0.15,
  "explanation": {
    "top_features": {
      "credit_score": -0.32,
      "debt_to_income": 0.18,
      "num_late_payments": -0.12
    }
  }
}
```

### Batch Predict
```http
POST /api/batch-predict
Content-Type: application/json
Authorization: Bearer <token>
```
**Request Body** — Array of applicant objects (same schema as single predict).

**Response** `200 OK`
```json
{
  "predictions": [
    {"risk_score": 0.15, "risk_level": "low"},
    {"risk_score": 0.72, "risk_level": "high"}
  ],
  "count": 2
}
```

### Model Info
```http
GET /api/model-info
```
**Response** `200 OK`
```json
{
  "model_type": "VotingClassifier",
  "features": ["age", "income", "..."],
  "metrics": "<real metrics loaded from reports/metrics.json>"
}
```
*Note: Real held-out test metrics are written to `reports/metrics.json` after running `train_model.py`. If the metrics file does not exist, `metrics` is `null`.*

### Authentication
```http
POST /api/auth/login
Content-Type: application/json
```
**Request Body**
```json
{
  "username": "admin",
  "password": "password"
}
```
**Response** `200 OK`
```json
{
  "token": "eyJhbGciOi...",
  "expires_in": 3600
}
```

### Prediction History
```http
GET /api/history
Authorization: Bearer <token>
```

---

## 📖 Usage Guide

### Training the Model

```bash
# Train the ensemble model with default settings
python train_model.py
```

This will:
1. Load sample data from `data/sample_credit_data.csv`
2. Preprocess features and apply SMOTE balancing
3. Train XGBoost, LightGBM, and the ensemble model
4. Evaluate all models and log metrics to MLflow
5. Generate SHAP explainability plots
6. Save models to `models/` and evaluation report to `reports/`

### Making Predictions via API

```bash
# Single prediction
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <your-token>" \
  -d '{"age": 35, "income": 65000, "loan_amount": 15000, "credit_score": 720, ...}'
```

### Using the Web Dashboard

1. Navigate to `http://localhost:5000`
2. Log in with your credentials
3. Use the prediction form to assess individual applicants
4. View SHAP explanations for each prediction
5. Browse prediction history

---

## 🐳 Docker Deployment

```bash
# Build and start all services
docker-compose up --build -d

# View logs
docker-compose logs -f web

# Stop services
docker-compose down
```

**Services:**
- **Web App**: `http://localhost:5000`
- **MLflow UI**: `http://localhost:5001`

---

## 📁 Project Structure

```
riskmodel/
├── app.py                  # Flask application factory
├── run.py                  # Application entry point
├── train_model.py          # Model training script
├── config.py               # App configuration
├── database.py             # Database setup
├── auth.py                 # JWT authentication
├── requirements.txt        # Python dependencies
├── Dockerfile              # Container definition
├── docker-compose.yml      # Multi-service orchestration
├── .env.example            # Environment variable template
├── .gitignore              # Git ignore rules
├── README.md               # This file
│
├── api/
│   ├── __init__.py
│   └── routes.py           # API route definitions
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py   # Data loading & preprocessing
│   ├── feature_engineering.py  # Feature creation & selection
│   ├── model_training.py       # Model training & evaluation
│   └── explainability.py       # SHAP explanations
│
├── templates/
│   ├── base.html           # Base template
│   ├── index.html          # Dashboard
│   ├── predict.html        # Prediction form
│   ├── results.html        # Results display
│   ├── history.html        # Prediction history
│   └── login.html          # Authentication
│
├── static/
│   ├── css/style.css       # Custom styles
│   ├── js/main.js          # Frontend logic
│   └── shap/               # Generated SHAP plots
│
├── data/
│   └── sample_credit_data.csv  # Sample dataset
│
├── models/                 # Saved model artifacts
├── reports/                # Evaluation reports
│
└── tests/
    ├── __init__.py
    ├── test_preprocessing.py
    ├── test_model.py
    └── test_api.py
```

---

## 👥 Team Members

| Name | Role |
|------|------|
| **Shreyash Kashyap** | Team Member |
| **Vandana Jain** | Team Member |
| **Aryan Gupta** | Team Member |
| **Jaya Gupta** | Team Member |

---

## 📄 License

This project is licensed under the **MIT License**.

```
MIT License

Copyright (c) 2024 RiskModel Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Checking probability explanations

Run `python -m scripts.verify_shap` from the repository root with the same
environment used to train the saved model. This read-only check compares
50 held-out predictions with the sum of their grouped contributions plus
the baseline. Restart Flask workers after replacing fitted artifacts.

For both prediction routes, `shap_explanation` contains signed changes in
default probability for transformed columns. A value of +0.02 means +2
percentage points. The legacy `average_of_xgboost_and_lightgbm_shap_values`
key aliases the same probability contributions. The API retains full score
precision and the UI rounds for display. Use `shap_metadata.base_value`
plus **all** raw terms, or the grouped terms alone, to reconstruct the score.
The chart shows up to eight groups. One-hot terms are summed by input column.
Derived features stay separate. Interventional Tree SHAP describes the
fitted model and may consider combinations of related features that are
unusual in observed data. It does not establish causation.

Both trees share 64 transformed training rows selected with seed 42 before
oversampling. New preprocessors include this reference sample. Treat them
as sensitive training artifacts. For older preprocessors the application
reconstructs the default stratified split from the local CSV and checks
scaled training moments. This consistency check cannot prove historical
split membership. Metadata distinguishes reconstructed and embedded samples.
Missing or incompatible backgrounds and reconstruction errors above 1e-5
disable explanations while preserving the prediction. Older history entries
without metadata retain their original units. Existing static plots are
unchanged until regenerated with the updated code.

### Comparing models (Task 10D)

Run `python -m scripts.compare_models` in the training environment.
Add `--json` for full metrics. The command reads the four local model
artifacts and the CSV without retraining, changing the dashboard or writing
reports. Use files from the same training run. Reconstructing the seed-42
split cannot establish which rows a historical model actually saw.

On the synthetic 1,000-row test split (206 defaults), an isolated run with
the pinned ML versions reproduced the [saved evaluation](reports/model_evaluation.txt).
The following counts use each classifier's binary predict method.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier (lower is better) | Missed defaults | False alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always predict repayment | 79.4% | 0%* | 0% | 0 | 0.5000 | 0.2060 | 206 | 0 |
| XGBoost | 78.2% | 47.22% | 49.51% | 0.4834 | 0.7506 | 0.1623 | 104 | 114 |
| LightGBM | 81.4% | 56.17% | 44.17% | 0.4946 | 0.7605 | 0.1447 | 115 | 71 |
| Soft voting | 79.8% | 51.06% | 46.60% | 0.4873 | 0.7573 | 0.1522 | 110 | 92 |

*Precision is undefined with no positive predictions. The script displays zero.

LightGBM leads on accuracy and precision. XGBoost catches the most defaults.
The ensemble catches five more defaults than LightGBM at the cost of 21 extra
false alarms. The LightGBM minus ensemble AUC gap was +0.0032 with a paired
95% bootstrap interval of -0.0013 to +0.0078. This interval uses 2,000
stratified resamples of the same test cases and excludes retraining variation.

The dashboard uses different decision points. Flagging medium and high
ensemble scores (at least 30%) catches 157 defaults with 324 false alarms.
Flagging only high scores (at least 60%) catches 65 with 33 false alarms.
Keep the existing demonstration model. Before changing it, define the cost
of missed defaults and unnecessary reviews, compare candidates and thresholds
on validation data, and confirm the choice on a fresh independent sample.
