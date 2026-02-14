import os
from fastapi import FastAPI, Depends, Request, Form, HTTPException
from fastapi.responses import RedirectResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlmodel import SQLModel, create_engine, Session, select
from starlette.middleware.sessions import SessionMiddleware

from .models import User, Ticket
from .auth import hash_pw, verify_pw, create_token
from .ml import predict_label

DB_URL = os.getenv("DB_URL", "sqlite:///./grievances.db")
engine = create_engine(DB_URL, echo=False)
SQLModel.metadata.create_all(engine)

app = FastAPI(title="Grievance Portal")
app.add_middleware(SessionMiddleware, secret_key=os.getenv("SESSION_SECRET","dev_session_secret"))

app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")


def get_session():
    with Session(engine) as session:
        yield session


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("login.html", {"request": request})


@app.get("/signup", response_class=HTMLResponse)
def signup_page(request: Request):
    return templates.TemplateResponse("signup.html", {"request": request})


@app.post("/signup")
def signup(email: str = Form(...), password: str = Form(...), role: str = Form("user"), session: Session = Depends(get_session)):
    existing = session.exec(select(User).where(User.email == email)).first()
    if existing:
        raise HTTPException(400, "Email already registered")
    u = User(email=email, password_hash=hash_pw(password), role=role)
    session.add(u)
    session.commit()
    return RedirectResponse("/", status_code=303)


@app.post("/login_html")
def login_html(email: str = Form(...), password: str = Form(...), session: Session = Depends(get_session)):
    user = session.exec(select(User).where(User.email == email)).first()
    if not user or not verify_pw(password, user.password_hash):
        raise HTTPException(401, "Invalid credentials")
    token = create_token(user)
    response = RedirectResponse("/dashboard", status_code=303)
    response.set_cookie("token", token, httponly=True)
    return response


import jwt
JWT_SECRET = os.getenv("JWT_SECRET","dev_secret_change_me")


def get_user_from_cookie(request: Request, session: Session):
    token = request.cookies.get("token")
    if not token:
        return None
    try:
        user_id = int(jwt.decode(token, JWT_SECRET, algorithms=["HS256"])['sub'])
        return session.get(User, user_id)
    except Exception:
        return None


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request, session: Session = Depends(get_session)):
    user = get_user_from_cookie(request, session)
    if not user:
        return RedirectResponse("/", status_code=303)
    if user.role == "org":
        tickets = session.exec(select(Ticket).order_by(Ticket.created_at.desc())).all()
        return templates.TemplateResponse("org_dashboard.html", {"request": request, "user": user, "tickets": tickets})
    else:
        my_tickets = session.exec(select(Ticket).where(Ticket.user_id == user.id).order_by(Ticket.created_at.desc())).all()
        return templates.TemplateResponse("user_dashboard.html", {"request": request, "user": user, "tickets": my_tickets})


@app.get("/submit", response_class=HTMLResponse)
def submit_page(request: Request, session: Session = Depends(get_session)):
    user = get_user_from_cookie(request, session)
    if not user or user.role != "user":
        return RedirectResponse("/", status_code=303)
    return templates.TemplateResponse("submit.html", {"request": request, "user": user})


@app.post("/submit")
def submit_grievance(request: Request, text: str = Form(...), session: Session = Depends(get_session)):
    user = get_user_from_cookie(request, session)
    if not user or user.role != "user":
        return RedirectResponse("/", status_code=303)
    _, final_label = predict_label(text)
    t = Ticket(user_id=user.id, text=text, label=final_label)
    session.add(t)
    session.commit()
    return RedirectResponse(f"/ticket/{t.ticket_uid}", status_code=303)


@app.get("/ticket/{ticket_uid}", response_class=HTMLResponse)
def view_ticket(ticket_uid: str, request: Request, session: Session = Depends(get_session)):
    user = get_user_from_cookie(request, session)
    if not user:
        return RedirectResponse("/", status_code=303)
    t = session.exec(select(Ticket).where(Ticket.ticket_uid == ticket_uid)).first()
    if not t or (user.role != "org" and t.user_id != user.id):
        raise HTTPException(404, "Ticket not found")
    return templates.TemplateResponse("ticket_view.html", {"request": request, "user": user, "ticket": t})


@app.post("/org/update_status")
def update_status(ticket_uid: str = Form(...), status: str = Form(...), request: Request = None, session: Session = Depends(get_session)):
    user = get_user_from_cookie(request, session)
    if not user or user.role != "org":
        raise HTTPException(403, "Forbidden")
    t = session.exec(select(Ticket).where(Ticket.ticket_uid == ticket_uid)).first()
    if not t:
        raise HTTPException(404, "Ticket not found")
    t.status = status
    session.add(t)
    session.commit()
    return RedirectResponse("/dashboard", status_code=303)


@app.get("/logout")
def logout():
    resp = RedirectResponse("/", status_code=303)
    resp.delete_cookie("token")
    return resp

#uvicorn app.main:app --reload
