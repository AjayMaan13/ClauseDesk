"""Demo login. Three seeded users share one password from the environment.

Not real identity management. It exists so the user's role comes from a signed
token that the SERVER issued, never from anything the browser writes in a request
(a browser can send any text it likes, so it cannot be trusted to name its role).

How it works:
  1. POST /api/login with a username and the demo password.
  2. The server checks them and returns a token: a small signed JSON object
     (JWT) holding the username, the role and an expiry time.
  3. The browser sends the token back as "Authorization: Bearer <token>".
  4. current_user() below checks the signature and returns the user. Search
     endpoints use that user's role as the filter.
Nobody can change their role without the secret, because the signature
would no longer match.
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
    """The key that signs tokens. Refuse to run with a missing or short one."""
    secret = settings.session_secret.get_secret_value()
    if len(secret) < 32:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "login is not configured")
    return secret


def login(username: str, password: str) -> tuple[str, User]:
    """Check the credentials and return (token, user)."""
    secret = _secret()
    expected = settings.demo_password.get_secret_value()
    if not expected:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "login is not configured")

    # compare_digest takes the same time however many characters match, so an
    # attacker cannot guess the password one letter at a time by timing it.
    password_ok = hmac.compare_digest(password.encode(), expected.encode())
    # One message for both mistakes, so the error does not reveal which names exist.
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
    """Used with Depends(): turns the Authorization header into a User, or 401."""
    unauthorized = HTTPException(
        status.HTTP_401_UNAUTHORIZED, "log in first", {"WWW-Authenticate": "Bearer"}
    )
    if credentials is None:  # no token sent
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
    # Take the role from USERS, not from the token, so changing a user's role
    # in USERS takes effect immediately instead of when old tokens expire.
    if claims["sub"] not in USERS:
        raise unauthorized
    return User(claims["sub"], USERS[claims["sub"]])
