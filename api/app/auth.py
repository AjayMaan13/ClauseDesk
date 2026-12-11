"""Demo login. Three seeded users share one password from the environment.

Not real identity management: it exists so the role comes from a signed token
the server issued, never from anything the client writes in a request.
"""

import hmac
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

USERS = {"priya": "procurement", "harper": "hr", "lee": "legal"}
LIFETIME = timedelta(hours=8)
ALGORITHM = "HS256"

bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class User:
    name: str
    role: str


def _secret() -> str:
    secret = settings.session_secret.get_secret_value()
    if len(secret) < 32:  # fail closed rather than sign with a weak or empty key
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "login is not configured")
    return secret


def login(username: str, password: str) -> tuple[str, User]:
    secret = _secret()
    expected = settings.demo_password.get_secret_value()
    if not expected:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "login is not configured")
    password_ok = hmac.compare_digest(password.encode(), expected.encode())
    if not password_ok or username not in USERS:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "wrong username or password")
    user = User(username, USERS[username])
    token = jwt.encode(
        {"sub": user.name, "role": user.role, "exp": datetime.now(UTC) + LIFETIME},
        secret,
        algorithm=ALGORITHM,
    )
    return token, user


def current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> User:
    unauthorized = HTTPException(
        status.HTTP_401_UNAUTHORIZED, "log in first", {"WWW-Authenticate": "Bearer"}
    )
    if credentials is None:
        raise unauthorized
    try:
        claims = jwt.decode(
            credentials.credentials,
            _secret(),
            algorithms=[ALGORITHM],
            options={"require": ["exp", "sub", "role"]},
        )
    except jwt.InvalidTokenError:
        raise unauthorized from None
    # The user table wins over the token, so a changed role takes effect at once.
    if claims["sub"] not in USERS:
        raise unauthorized
    return User(claims["sub"], USERS[claims["sub"]])
