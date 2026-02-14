from typing import Optional
from datetime import datetime
from sqlmodel import SQLModel, Field
import ulid


def new_ticket_id() -> str:
    return str(ulid.new())


class User(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    email: str = Field(index=True, unique=True)
    password_hash: str
    role: str = Field(default="user")
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Ticket(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    ticket_uid: str = Field(default_factory=new_ticket_id, index=True, unique=True)
    user_id: int = Field(index=True)
    text: str
    label: str = Field(index=True)
    status: str = Field(default="open")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
