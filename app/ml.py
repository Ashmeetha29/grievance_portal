import re
import joblib
from typing import Tuple
from pathlib import Path

DATA_DIR = Path("data")
MODEL_PATH = DATA_DIR / "grievance_classifier.pkl"
VECT_PATH  = DATA_DIR / "tfidf_vectorizer.pkl"


def clean_text(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r'[^a-zA-Z\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0980-\u09FF ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

try:
    from chatbot_predict import rule_override
except Exception:
    def rule_override(text: str, pred: str) -> str:
        return pred

_model = None
_vect = None


def load_model():
    global _model, _vect
    if _model is None or _vect is None:
        _model = joblib.load(MODEL_PATH)
        _vect = joblib.load(VECT_PATH)
    return _model, _vect


def predict_label(text: str) -> Tuple[str, str]:
    model, vect = load_model()
    cleaned = clean_text(text)
    if isinstance(vect, dict) and 'word_vect' in vect and 'char_vect' in vect:
        from scipy.sparse import hstack
        Xw = vect['word_vect'].transform([cleaned])
        Xc = vect['char_vect'].transform([cleaned])
        X = hstack([Xw, Xc])
    else:
        X = vect.transform([cleaned])
    model_pred = model.predict(X)[0]
    final_pred = rule_override(text, model_pred)
    return model_pred, final_pred
