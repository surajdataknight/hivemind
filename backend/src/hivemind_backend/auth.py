"""who is calling: the fake sign-in's session token, and the case token every other api asks for.

session token: the made-up app signs a customer in and hands the chat screen this token. hivemind checks it.
case token: hivemind mints it for one customer's support chat, with the scopes it may use. the backend takes the
customer from this token, never from a path or a query, so a model-picked argument cannot reach another customer.
both are hs256 jwts; the two keys come from the environment (see example.env).
"""

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Annotated

import jwt
from fastapi import Depends, Header
from starlette.exceptions import HTTPException

ALGORITHM = "HS256"
SESSION_ISSUER = "hivemart-app"
SESSION_AUDIENCE = "hivemind-support"
SESSION_TTL = timedelta(hours=12)
CASE_ISSUER = "hivemind"
CASE_AUDIENCE = "simulated-business"
CASE_TOKEN_MAX_TTL = timedelta(minutes=30)
MIN_KEY_BYTES = 32


def signing_key(name: str) -> str:
    key = os.environ.get(name, "")
    if len(key.encode()) < MIN_KEY_BYTES:
        raise RuntimeError(f"{name} is not set or shorter than {MIN_KEY_BYTES} characters; see example.env")
    return key


def issue_session_token(customer_id: str, session_id: str, now: datetime | None = None) -> tuple[str, datetime]:
    now = now or datetime.now(timezone.utc)
    expires = now + SESSION_TTL
    claims = {"iss": SESSION_ISSUER, "aud": SESSION_AUDIENCE, "sub": customer_id, "sid": session_id,
              "iat": now, "exp": expires}
    return jwt.encode(claims, signing_key("HM_SESSION_SECRET"), algorithm=ALGORITHM), expires


@dataclass(frozen=True)
class Caller:
    customer_id: str
    session_id: str
    scopes: frozenset[str]


def unauthenticated(detail: str) -> HTTPException:
    return HTTPException(status_code=401, detail=detail)


def read_case_token(token: str) -> Caller:
    try:
        claims = jwt.decode(token, signing_key("HM_CASE_TOKEN_SECRET"), algorithms=[ALGORITHM],
                            audience=CASE_AUDIENCE, issuer=CASE_ISSUER,
                            options={"require": ["exp", "iat", "sub", "sid", "scopes"]})
    except jwt.ExpiredSignatureError:
        raise unauthenticated("the case token has expired") from None
    except jwt.InvalidTokenError:
        raise unauthenticated("the case token is not valid") from None
    if claims.get("svc"):  # a service token is never a customer's
        raise unauthenticated("the case token is not valid")
    if claims["exp"] - claims["iat"] > CASE_TOKEN_MAX_TTL.total_seconds():
        raise unauthenticated("the case token lives longer than 30 minutes")
    scopes = claims["scopes"]
    if not isinstance(scopes, list) or not all(isinstance(s, str) for s in scopes):
        raise unauthenticated("the case token is not valid")
    return Caller(customer_id=claims["sub"], session_id=claims["sid"], scopes=frozenset(scopes))


def caller(authorization: Annotated[str | None, Header()] = None) -> Caller:
    if not authorization or not authorization.startswith("Bearer "):
        raise unauthenticated("send the case token as `Authorization: Bearer <token>`")
    return read_case_token(authorization.removeprefix("Bearer "))


def scope(needed: str):
    """a dependency that lets the call through only when the case token carries this scope."""

    def check(who: Annotated[Caller, Depends(caller)]) -> Caller:
        if needed not in who.scopes:
            raise HTTPException(status_code=403, detail=f"the case token lacks the scope {needed}")
        return who

    return Depends(check)


# the executive's console: a made-up staff sign-in, like the customers', with a token of its own audience, so a
# customer's session or a case token never opens it

CONSOLE_AUDIENCE = "hivemart-console"
CONSOLE_TTL = timedelta(hours=12)


def issue_console_token(executive_id: str, now: datetime | None = None) -> tuple[str, datetime]:
    now = now or datetime.now(timezone.utc)
    expires = now + CONSOLE_TTL
    claims = {"iss": SESSION_ISSUER, "aud": CONSOLE_AUDIENCE, "sub": executive_id, "role": "executive",
              "iat": now, "exp": expires}
    return jwt.encode(claims, signing_key("HM_SESSION_SECRET"), algorithm=ALGORITHM), expires


def executive(authorization: Annotated[str | None, Header()] = None) -> str:
    """the signed-in executive's id."""
    if not authorization or not authorization.startswith("Bearer "):
        raise unauthenticated("send the console token as `Authorization: Bearer <token>`")
    try:
        claims = jwt.decode(authorization.removeprefix("Bearer "), signing_key("HM_SESSION_SECRET"),
                            algorithms=[ALGORITHM], audience=CONSOLE_AUDIENCE, issuer=SESSION_ISSUER,
                            options={"require": ["exp", "iat", "sub", "role"]})
    except jwt.ExpiredSignatureError:
        raise unauthenticated("the console session has expired; sign in again") from None
    except jwt.InvalidTokenError:
        raise unauthenticated("the console token is not valid") from None
    if claims["role"] != "executive":
        raise unauthenticated("the console token is not valid")
    return claims["sub"]


# hivemind's own service token (blueprint 5.9): for what belongs to no one customer, such as reading the business's
# events. signed with the case token key; it names no customer and opens no customer's data

SERVICE_SUBJECT = "hivemind"


def service(needed: str):
    def check(authorization: Annotated[str | None, Header()] = None) -> str:
        if not authorization or not authorization.startswith("Bearer "):
            raise unauthenticated("send the service token as `Authorization: Bearer <token>`")
        try:
            claims = jwt.decode(authorization.removeprefix("Bearer "), signing_key("HM_CASE_TOKEN_SECRET"),
                                algorithms=[ALGORITHM], audience=CASE_AUDIENCE, issuer=CASE_ISSUER,
                                options={"require": ["exp", "iat", "sub", "svc", "scopes"]})
        except jwt.ExpiredSignatureError:
            raise unauthenticated("the service token has expired") from None
        except jwt.InvalidTokenError:
            raise unauthenticated("the service token is not valid") from None
        if claims["sub"] != SERVICE_SUBJECT or claims["svc"] is not True or claims["exp"] - claims["iat"] > \
                CASE_TOKEN_MAX_TTL.total_seconds():
            raise unauthenticated("the service token is not valid")
        if needed not in claims["scopes"]:
            raise HTTPException(status_code=403, detail=f"the service token lacks the scope {needed}")
        return claims["sub"]

    return Depends(check)
