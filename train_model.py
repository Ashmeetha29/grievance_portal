import pandas as pd, re, numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

CSV_PATH = "multilingual_grievance_dataset_utf8.csv"
MODEL_PATH = "grievance_classifier.pkl"
VECT_PATH = "tfidf_vectorizer.pkl"

def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r'[^a-zA-Z\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0980-\u09FF ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

df = pd.read_csv(CSV_PATH)
if 'complaint_text' not in df.columns and 'sentence' in df.columns:
    df = df.rename(columns={'sentence':'complaint_text'})
elif 'complaint_text' not in df.columns:
    raise KeyError(f"Expected text column; columns: {list(df.columns)}")

df['cleaned_text'] = df['complaint_text'].apply(clean_text)
X = df['cleaned_text'].values
y = df['label'].values
labels_sorted = sorted(pd.Series(y).unique())

word_vect = TfidfVectorizer(max_features=6000, ngram_range=(1,2))
char_vect = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=2, max_features=6000)

from scipy.sparse import hstack

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.empty_like(y, dtype=object)
fold_acc = []

for i, (tr, va) in enumerate(skf.split(X, y), 1):
    X_tr, X_va = X[tr], X[va]
    y_tr, y_va = y[tr], y[va]

    Xw_tr = word_vect.fit_transform(X_tr)
    Xw_va = word_vect.transform(X_va)

    Xc_tr = char_vect.fit_transform(X_tr)
    Xc_va = char_vect.transform(X_va)

    X_tr_all = hstack([Xw_tr, Xc_tr])
    X_va_all = hstack([Xw_va, Xc_va])

    model = LogisticRegression(max_iter=500, class_weight='balanced', n_jobs=None)
    model.fit(X_tr_all, y_tr)

    pred = model.predict(X_va_all)
    oof[va] = pred
    acc = accuracy_score(y_va, pred)
    print(f"Fold {i} acc: {acc:.4f}")
    fold_acc.append(acc)

print("\nOOF accuracy:", accuracy_score(y, oof))
print("\nOOF report:\n", classification_report(y, oof))
cm = confusion_matrix(y, oof, labels=labels_sorted)
print("Labels:", labels_sorted)
print("OOF confusion matrix:\n", cm)

Xw_all = word_vect.fit_transform(X)
Xc_all = char_vect.fit_transform(X)
X_all = hstack([Xw_all, Xc_all])

final_model = LogisticRegression(max_iter=500, class_weight='balanced')
final_model.fit(X_all, y)

joblib.dump(final_model, MODEL_PATH)
joblib.dump({'word_vect': word_vect, 'char_vect': char_vect}, VECT_PATH)
print("Saved model and vectorizers.")
