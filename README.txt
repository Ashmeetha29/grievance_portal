Setup
-----
1) Create venv and install deps:
   python -m venv .venv
   .venv\Scripts\activate  (Windows)
   pip install fastapi uvicorn sqlmodel passlib[bcrypt] pyjwt ulid-py joblib scipy scikit-learn jinja2 itsdangerous python-multipart

2) Place model files in data/:
   grievance_portal/data/grievance_classifier.pkl
   grievance_portal/data/tfidf_vectorizer.pkl

3) Run the app:
   uvicorn app.main:app --reload
   Open http://127.0.0.1:8000

Use
---
- Sign up a Citizen (user) and an Organization (org).
- Citizen submits grievances at /submit; a unique Ticket ID is created and shown.
- Organization views all tickets and updates status on the org dashboard.
