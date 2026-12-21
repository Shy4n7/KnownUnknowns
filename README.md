<img width="1692" height="930" alt="KnownUnknowns banner" src="https://github.com/user-attachments/assets/ea924a9d-83fc-4afe-81ca-a1d59bfd4ef4" />



# KnownUnknowns

**House price API that returns a calibrated range with every estimate, using split conformal prediction.**

KnownUnknowns wraps a trained regression model with conformal prediction so the API can return both a point estimate and a statistically calibrated uncertainty interval.

![Dashboard showing an estimate with its 95% range](docs/dashboard.png)

## Results

Measured with the shipped config (`random_forest`, seed 42) on the 1,460-house Ames dataset:

| Metric | Value |
|---|---|
| Split | 876 train / 292 calibration / 292 test |
| Test RMSE | $33,120 |
| Conformal margin (95% target) | plus or minus $66,245 |
| Empirical coverage on the test set | 94.9% |

The model only sees five features a buyer would know, so the range is wide. That is the point: the API says so instead of hiding it.

---

## The Problem: A Number Without a Margin is a Guess

A model that predicts "$240,000" for a house gives you an answer, but not the whole answer. Standard accuracy metrics measure average performance across a test set. They do not explain how much to trust any individual prediction. For real estate and other decision-heavy systems, the uncertainty around a prediction matters as much as the prediction itself.

---

## The Solution: Conformal Prediction

Conformal prediction wraps a trained model and produces a **coverage-calibrated interval** for regression. For this project, the default target coverage is 95%.

The guarantee is non-parametric and distribution-free under the usual conformal assumption that calibration and future examples are exchangeable.

### How It Works

1. **Train** a model on 60% of the data.
2. **Calibrate** on a separate 20% hold-out set:
   - Compute absolute residuals: `score = |true_price - predicted_price|`
   - Find the conformal quantile -> margin `q`
3. **Predict** on new inputs:
   - Point estimate: `prediction`
   - Interval: `[prediction - q, prediction + q]`

On held-out data, the interval is expected to contain the true sale price at approximately the configured confidence level.

---

## Current Dataset

The current implementation trains on the **Ames Housing** dataset from OpenML (`house_prices`). It predicts individual house sale prices in dollars.

### Input Features

| Feature | Description |
|---------|-------------|
| `GrLivArea` | Above-ground living area in square feet |
| `BedroomAbvGr` | Number of bedrooms above grade |
| `FullBath` | Number of full bathrooms |
| `OverallQual` | Overall material and finish quality, from 1 to 10 |
| `YearBuilt` | Original construction year |

---

## System Architecture

```mermaid
graph LR
  subgraph Training
    A[(Housing Data)] -->|trains| B[Regression Model]
    B -->|calibrates| C[Uncertainty Wrapper]
  end

  D[Dashboard] -->|request| E[FastAPI]
  E -->|loads| C
  C -->|estimate and range| E
  E -->|response| D
```

---

## Architecture

```text
KnownUnknowns/
|-- ml/
|   |-- config.json       # task type, model type, confidence level, model params
|   |-- wrapper.py        # UncertaintyWrapper conformal layer
|   |-- train.py          # trains model, calibrates wrapper, saves wrapper.pkl
|   |-- conformal.py      # re-exports UncertaintyWrapper for compatibility
|   `-- wrapper.pkl       # generated trained + calibrated wrapper
|
|-- app/
|   |-- main.py           # FastAPI routes
|   |-- models.py         # prediction business logic
|   |-- schemas.py        # Pydantic request and response models
|   `-- utils.py          # wrapper loading and logging
|
|-- dashboard/
|   `-- streamlit_app.py  # UI for estimates and confidence intervals
|
|-- tests/
|   |-- test_api.py       # API integration tests
|   `-- test_conformal.py # conformal wrapper unit tests
|
|-- .github/workflows/ci.yml  # trains the model, then runs the tests
|
|-- requirements.txt
|-- Dockerfile
`-- README.md
```

---

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Train and Calibrate

```bash
python -m ml.train
```

This downloads the Ames Housing dataset, trains the model configured in `ml/config.json`, calibrates the conformal margin, and saves `ml/wrapper.pkl`.

Output:

```text
Train: 876 | Calibration: 292 | Test: 292
Conformal margin q = $66,245  (covers 95% of outcomes)
Test RMSE: $33,120 | Empirical coverage: 0.949 (target 0.95)
```

The exact values may differ depending on model configuration and dependency versions.

### 3. Start the API

```bash
uvicorn app.main:app --reload
```

API: `http://localhost:8000`

Interactive docs: `http://localhost:8000/docs`

### 4. Start the Dashboard

```bash
streamlit run dashboard/streamlit_app.py
```

Dashboard: `http://localhost:8501`

---

## Docker

```bash
docker build -t known-unknowns .
docker run -p 8000:8000 known-unknowns
```

The Docker image trains and calibrates the model during build so the API can serve predictions when the container starts.

---

## API Reference

### `GET /health`

Returns model loading and calibration metadata.

Example response:

```json
{
  "status": "ok",
  "model_loaded": true,
  "calibrated": true,
  "task_type": "regression",
  "features": ["GrLivArea", "BedroomAbvGr", "FullBath", "OverallQual", "YearBuilt"],
  "margin": 66245.23,
  "confidence_level": 0.95
}
```

### `POST /predict`

Returns the point prediction only.

Request:

```json
{
  "features": {
    "GrLivArea": 1500,
    "BedroomAbvGr": 3,
    "FullBath": 2,
    "OverallQual": 6,
    "YearBuilt": 1990
  }
}
```

Response:

```json
{
  "prediction": 180882.49,
  "prediction_usd": "$180,882"
}
```

### `POST /predict_with_uncertainty`

Returns the point prediction plus the conformal interval.

Request:

```json
{
  "features": {
    "GrLivArea": 1500,
    "BedroomAbvGr": 3,
    "FullBath": 2,
    "OverallQual": 6,
    "YearBuilt": 1990
  }
}
```

Response:

```json
{
  "prediction": 180882.49,
  "prediction_usd": "$180,882",
  "lower_bound": 114637.26,
  "upper_bound": 247127.72,
  "lower_bound_usd": "$114,637",
  "upper_bound_usd": "$247,128",
  "interval_width": 132490.4563,
  "margin": 66245.2282,
  "confidence_level": 0.95
}
```

The margin is fixed at calibration time, so every house gets the same interval width. Coverage holds on average across houses, not separately for each type of house.

---

## Model Configuration

Edit `ml/config.json` and re-run training:

```json
{
  "task_type": "regression",
  "model_type": "random_forest",
  "confidence_level": 0.95,
  "random_state": 42,
  "model_params": {
    "n_estimators": 300,
    "max_depth": 14,
    "min_samples_split": 4,
    "n_jobs": -1
  }
}
```

Available regression `model_type` values:

- `random_forest`
- `gradient_boosting`
- `linear_regression`
- `ridge`

---

## Bring Your Own Model

Any sklearn-style regression model can be wrapped as long as it implements `predict(X)`.

```python
import pickle
import numpy as np
from ml.wrapper import UncertaintyWrapper

with open("my_model.pkl", "rb") as f:
    model = pickle.load(f)

X_cal = np.load("my_calibration_X.npy")
y_cal = np.load("my_calibration_y.npy")

wrapper = UncertaintyWrapper(model, task_type="regression", alpha=0.05)
q = wrapper.calibrate(X_cal, y_cal)
print(f"Conformal margin: {q:.2f}")
wrapper.save()
```

For classification experiments, `UncertaintyWrapper` also contains prediction-set logic for models that implement `predict_proba(X)`. The shipped API, dashboard, training pipeline, and tests are currently focused on regression.

---

## Tests

The API tests expect a trained `ml/wrapper.pkl` to exist.

```bash
python -m ml.train
pytest tests/ -v
```

---

## Tech Stack

Python 3.11, scikit-learn, FastAPI, Pydantic, Streamlit, pytest, Docker, GitHub Actions.

## Limitations

- **Same width for every house.** Split conformal with absolute residuals gives one margin. A cheap house and an expensive one both get plus or minus $66,245. Normalized scores or conformalized quantile regression would adapt the width.
- **Marginal coverage only.** The 95% holds on average, assuming new houses look like the calibration data (Ames, Iowa, 2006 to 2010).

## What I Learned

- The guarantee comes from the calibration split, not from the model. Any scikit-learn regressor can be swapped in and the coverage target still holds.
- The finite-sample correction, `ceil((n + 1)(1 - alpha)) / n`, matters with only 292 calibration points.
- Good coverage does not mean useful intervals. Width has to be reported next to coverage.
- Keeping the scaler inside the saved wrapper stops training and serving from preprocessing inputs differently.

## License

[MIT](LICENSE)

---

*For educational and research purposes only. Not financial or real estate advice.*
