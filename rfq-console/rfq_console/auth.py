"""Console authentication: bcrypt passwords, signed session cookie, CSRF, login rate limit."""
from __future__ import annotations

import hmac
import secrets
import time
from dataclasses import dataclass

import bcrypt
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from .config import Settings
from .db import Database, now_iso

COOKIE = "rfqc_session"
ROLES = ("admin", "viewer")


def hash_password(password: str) -> str:
    if len(password) < 10:
        raise ValueError("password must be at least 10 characters")
    return bcrypt.hashpw(password.encode("utf-8")[:72], bcrypt.gensalt(rounds=12)).decode()


def check_password(password: str, pw_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8")[:72], pw_hash.encode())
    except ValueError:
        return False


# A real hash to compare against when the user does not exist (constant-ish timing).
_DUMMY_HASH = bcrypt.hashpw(b"not-a-real-password", bcrypt.gensalt(rounds=12)).decode()


def add_user(db: Database, email: str, password: str, role: str = "admin") -> int:
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    email = email.strip().lower()
    if "@" not in email:
        raise ValueError("email looks invalid")
    if db.one("SELECT id FROM users WHERE email = ?", (email,)):
        raise ValueError(f"user {email} already exists")
    return db.execute("INSERT INTO users (email, pw_hash, role, created_at) VALUES (?,?,?,?)",
                      (email, hash_password(password), role, now_iso()))


def set_password(db: Database, email: str, password: str) -> None:
    row = db.one("SELECT id FROM users WHERE email = ?", (email.strip().lower(),))
    if not row:
        raise ValueError(f"no user {email}")
    db.update("users", row["id"], pw_hash=hash_password(password))


def ensure_first_admin(settings: Settings, db: Database) -> str | None:
    """Create the first admin from ADMIN_EMAIL / ADMIN_PASSWORD when the users table is empty."""
    if not settings.admin_email or not settings.admin_password:
        return None
    if db.one("SELECT id FROM users LIMIT 1"):
        return None
    add_user(db, settings.admin_email, settings.admin_password, "admin")
    return settings.admin_email


@dataclass
class User:
    id: int
    email: str
    role: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


class Sessions:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.serializer = URLSafeTimedSerializer(settings.session_secret, salt="rfqc-session-v1")

    def dump(self, data: dict) -> str:
        return self.serializer.dumps(data)

    def load(self, raw: str | None) -> dict | None:
        if not raw:
            return None
        try:
            data = self.serializer.loads(raw, max_age=self.settings.session_max_age_s)
        except (BadSignature, SignatureExpired):
            return None
        return data if isinstance(data, dict) else None

    def new(self, uid: int | None = None) -> dict:
        return {"uid": uid, "csrf": secrets.token_urlsafe(32), "iat": int(time.time())}

    def cookie_kwargs(self) -> dict:
        return {
            "key": COOKIE,
            "httponly": True,
            "samesite": "lax",
            "secure": self.settings.cookie_secure,
            "path": self.settings.root_path or "/",
            "max_age": self.settings.session_max_age_s,
        }


def csrf_ok(session: dict | None, token: str | None) -> bool:
    if not session or not token or not session.get("csrf"):
        return False
    return hmac.compare_digest(str(session["csrf"]), str(token))


class LoginLimiter:
    """Failed attempts per (ip, email) within a window, stored in SQLite."""

    def __init__(self, settings: Settings, db: Database):
        self.s = settings
        self.db = db

    @staticmethod
    def key(ip: str, email: str) -> str:
        return f"{ip}|{email.strip().lower()}"

    def blocked_for(self, ip: str, email: str) -> int:
        """Seconds until the next attempt is allowed (0 = allowed)."""
        now = time.time()
        rows = self.db.all("SELECT ts FROM login_failures WHERE key = ? AND ts > ? ORDER BY ts",
                           (self.key(ip, email), now - self.s.login_window_s))
        if len(rows) < self.s.login_max_attempts:
            return 0
        oldest = rows[-self.s.login_max_attempts]["ts"]
        return max(1, int(oldest + self.s.login_window_s - now))

    def fail(self, ip: str, email: str) -> None:
        now = time.time()
        self.db.execute("INSERT INTO login_failures (key, ts) VALUES (?, ?)", (self.key(ip, email), now))
        self.db.execute("DELETE FROM login_failures WHERE ts < ?", (now - 24 * 3600,))

    def success(self, ip: str, email: str) -> None:
        self.db.execute("DELETE FROM login_failures WHERE key = ?", (self.key(ip, email),))


def authenticate(db: Database, email: str, password: str) -> User | None:
    row = db.one("SELECT * FROM users WHERE email = ?", (email.strip().lower(),))
    if row is None:
        check_password(password, _DUMMY_HASH)
        return None
    if not check_password(password, row["pw_hash"]):
        return None
    db.update("users", row["id"], last_login_at=now_iso())
    return User(row["id"], row["email"], row["role"])


def get_user(db: Database, uid: int | None) -> User | None:
    if not uid:
        return None
    row = db.one("SELECT id, email, role FROM users WHERE id = ?", (uid,))
    return User(row["id"], row["email"], row["role"]) if row else None
