"""Email + password auth: argon2 hashes, HS256 JWT in an httpOnly cookie (or Bearer header)."""
from __future__ import annotations

import base64
import hashlib
import re
import time

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from . import config

COOKIE = "kdrive_session"
_ph = PasswordHasher()
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(pw: str) -> str:
    return _ph.hash(pw)


def verify_password(hashed: str, pw: str) -> bool:
    try:
        return _ph.verify(hashed, pw)
    except VerifyMismatchError:
        return False


def validate_signup(email: str, pw: str) -> str | None:
    if not EMAIL_RE.match(email or ""):
        return "enter a valid email address"
    if len(pw or "") < 8:
        return "password must be at least 8 characters"
    return None


def issue_token(user_id: int) -> str:
    now = int(time.time())
    return jwt.encode({"sub": str(user_id), "iat": now, "exp": now + config.JWT_TTL_S},
                      config.JWT_SECRET, algorithm="HS256")


def user_id_from_token(token: str | None) -> int | None:
    if not token:
        return None
    try:
        return int(jwt.decode(token, config.JWT_SECRET, algorithms=["HS256"])["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        return None


# ---- secrets at rest (HF tokens) --------------------------------------------------------

def _fernet():
    from cryptography.fernet import Fernet
    key = config.FERNET_KEY or base64.urlsafe_b64encode(
        hashlib.sha256(config.JWT_SECRET.encode()).digest()).decode()
    return Fernet(key.encode())


def encrypt(secret: str) -> str:
    return _fernet().encrypt(secret.encode()).decode()


def decrypt(blob: str) -> str:
    return _fernet().decrypt(blob.encode()).decode()
