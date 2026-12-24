"""Who is asking (ADR-7, ADR-10, ADR-11). Checks Supabase tokens; never sees a password."""
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import jwt
from fastapi import Header, HTTPException, Request


@dataclass(frozen=True)
class User:
    id: str
    email: str


LOCAL_USER = User("local", "")


def auth_mode() -> str:
    mode = os.getenv("AUTH_MODE", "off")
    if mode not in ("off", "required"):
        raise RuntimeError(f"AUTH_MODE must be 'off' or 'required', not {mode!r}")
    return mode


def issuer() -> str:
    return os.environ["SUPABASE_URL"].rstrip("/") + "/auth/v1"


@lru_cache(maxsize=1)
def jwks_client() -> jwt.PyJWKClient:
    # cache_keys keeps a key that was already seen, even if a later fetch fails.
    return jwt.PyJWKClient(f"{issuer()}/.well-known/jwks.json", cache_keys=True, timeout=5)


def verify(token: str) -> User:
    key = jwks_client().get_signing_key_from_jwt(token).key
    claims = jwt.decode(token, key, algorithms=["ES256", "RS256"], audience="authenticated",
                        issuer=issuer(), options={"require": ["exp", "sub"]})
    return User(claims["sub"], claims.get("email", ""))


def current_user(request: Request, authorization: Optional[str] = Header(None)) -> User:
    if auth_mode() == "off":
        user = LOCAL_USER
    else:
        scheme, _, token = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(status_code=401, detail="Sign in required")
        try:
            user = verify(token)
        except jwt.PyJWKClientConnectionError:
            raise HTTPException(status_code=503, detail="Login service unavailable")
        except jwt.PyJWTError:
            raise HTTPException(status_code=401, detail="Sign in required")
    request.state.user_id = user.id
    return user
