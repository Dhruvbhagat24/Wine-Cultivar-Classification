# Wine Cultivar Classification

## Setup
Python 3.10+ (tested on 3.13.5), CPU only. For exact reproducibility use the tested Python version.

```bash
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute training.ipynb --output training_executed.ipynb
python predict.py --input example_input.json
```

On Kaggle, import training.ipynb and select Run All. No external dataset or GPU is required.

## REST API
Start the API from the project directory:

```bash
python -m uvicorn app:app --reload
```

Open http://127.0.0.1:8000/docs to try the interactive Swagger UI. `GET /` is a
health check; `POST /predict` accepts exactly 13 numeric measurements, in the
feature order listed below, as JSON:

```json
{
  "measurements": [
    13.28, 1.64, 2.84, 15.5, 110.0, 2.6, 2.68,
    0.34, 1.36, 4.6, 1.09, 2.78, 880.0
  ]
}
```

A successful request returns a `cultivar_id` and probabilities for all three
cultivars. Invalid types or a measurement count other than 13 return HTTP 422.

## Dataset
scikit-learn load_wine: 178 samples, 13 features, 3 cultivars.
https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html

Feature order: alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols, flavanoids, nonflavanoid_phenols, proanthocyanins, color_intensity, hue, od280/od315_of_diluted_wines, proline.
The input is a JSON list of 13 finite numbers in this order and in the original dataset units.

## Cross-validation
80/20 stratified split, random_state=42; five shuffled stratified folds, random_state=42. Scaling is fitted inside each pipeline. Model choice uses training CV macro F1, then accuracy and name. The unspecified baseline and second classifier were interpreted as most-frequent DummyClassifier and LogisticRegression.

```text
              model  cv_accuracy  cv_macro_f1  cv_macro_f1_sd
Logistic regression       0.9791       0.9796          0.0305
          KNN (k=7)       0.9579       0.9579          0.0463
          KNN (k=5)       0.9507       0.9512          0.0408
          KNN (k=9)       0.9507       0.9512          0.0408
          KNN (k=3)       0.9369       0.9387          0.0299
 Unscaled KNN (k=5)       0.7047       0.6850          0.0384
     Dummy baseline       0.4012       0.1909          0.0039
```

## Final evaluation
Selected model: Logistic regression. Held-out accuracy: 0.9722. Macro F1: 0.9710. Test samples: 36. Wilson 95% accuracy interval: 0.858–0.995.
See final_metrics.json, misclassifications.csv and figures/ for details.

## Limitations
Small sample size, no external validation, possible measurement-unit mismatch. CV estimates are not guarantees of generalization. Only load trusted joblib artifacts.

## References and disclosure
Dataset and estimator implementations: scikit-learn documentation (https://scikit-learn.org/stable/). ChatGPT provided substantive assistance with implementation, documentation and testing. Candidate should review and understand the solution before submission.

## FastAPI REST API (Optional Bonus)
The project includes a FastAPI endpoint for real-time wine cultivar prediction. It reuses the saved preprocessing and classification pipeline without requiring model retraining.

### Start the API

```bash
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

Open the interactive Swagger documentation at:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | API health check |
| POST | `/predict` | Predict wine cultivar |

### Example Request

```json
{
  "measurements": [
    13.28, 1.64, 2.84, 15.5, 110.0,
    2.6, 2.68, 0.34, 1.36, 4.6,
    1.09, 2.78, 880.0
  ]
}
```

### Example Response

```json
{
  "cultivar_id": 0,
  "probabilities": {
    "0": 0.9887307840782973,
    "1": 0.008806868236419973,
    "2": 0.002462347685282842
  }
}
```

The endpoint requires exactly 13 finite numeric measurements in the original dataset feature order. Invalid inputs return HTTP 422, while successful predictions return HTTP 200.
