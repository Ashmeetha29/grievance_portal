from datetime import datetime, timedelta
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from sqlmodel import Session
from passlib.context import CryptContext
import jwt, os
from .models import User

JWT_SECRET = os.getenv("JWT_SECRET", "dev_secret_change_me")
ALGO = "HS256"
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/login")
pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_pw(pw: str) -> str:
    return pwd_ctx.hash(pw)


def verify_pw(pw: str, h: str) -> bool:
    return pwd_ctx.verify(pw, h)


def create_token(user: User) -> str:
    payload = {"sub": str(user.id), "email": user.email, "role": user.role, "exp": datetime.utcnow() + timedelta(days=2)}
    return jwt.encode(payload, JWT_SECRET, algorithm=ALGO)


def get_current_user(session: Session, token: str = Depends(oauth2_scheme)) -> User:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[ALGO])
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token")
    user_id = int(payload["sub"])
    user = session.get(User, user_id)
    if not user:
        raise HTTPException(401, "User not found")
    return user


def require_role(role: str):
    def dep(user: User = Depends(get_current_user)):
        if user.role != role:
            raise HTTPException(403, "Forbidden")
        return user
    return dep
