# Wine Cultivar Classification

## Setup
Python 3.10+ (tested on 3.13.5), CPU only. For exact reproducibility use the tested Python version.

```bash
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute training.ipynb --output training_executed.ipynb
python predict.py --input example_input.json
```

On Kaggle, import training.ipynb and select Run All. No external dataset or GPU is required.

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
