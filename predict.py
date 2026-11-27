import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / 'final_model.joblib'

def predict(values, model_path=MODEL_PATH):
    if not isinstance(values, (list, tuple)) or len(values) != 13:
        raise ValueError('Provide exactly 13 chemical measurements.')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        raise ValueError('All measurements must be numeric.')
    if not np.isfinite(np.asarray(values, dtype=float)).all():
        raise ValueError('Measurements must be finite.')
    model = joblib.load(model_path)
    row = pd.DataFrame([values], columns=model.feature_names_in_)
    cultivar = int(model.predict(row)[0])
    probabilities = model.predict_proba(row)[0]
    return {'cultivar_id': cultivar, 'probabilities': {str(int(c)): float(p) for c,p in zip(model.classes_, probabilities)}}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict wine cultivar from 13 ordered measurements.')
    parser.add_argument('measurements', nargs='*', type=float)
    parser.add_argument('--input', type=Path, help='JSON file containing a list of 13 numbers')
    args = parser.parse_args()
    try:
        if args.input and args.measurements:
            raise ValueError('Choose positional measurements or --input, not both.')
        values = json.loads(args.input.read_text()) if args.input else args.measurements
        print(json.dumps(predict(values), indent=2))
    except (ValueError, TypeError, OSError, OverflowError) as exc:
        parser.error(str(exc))
