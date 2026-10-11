"""Admin CLI.

    python -m rfq_console.manage add-user <email> [--role admin|viewer]   (prompts for password)
    python -m rfq_console.manage set-password <email>
    python -m rfq_console.manage list-users
"""
from __future__ import annotations

import argparse
import getpass
import sys

from . import auth
from .config import Settings
from .db import Database


def _prompt_password() -> str:
    pw = getpass.getpass("Password (min 10 chars): ")
    if pw != getpass.getpass("Repeat password: "):
        raise SystemExit("Passwords do not match.")
    return pw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rfq_console.manage")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_add = sub.add_parser("add-user", help="create a console user")
    p_add.add_argument("email")
    p_add.add_argument("--role", choices=auth.ROLES, default="admin")
    p_pw = sub.add_parser("set-password", help="change a user's password")
    p_pw.add_argument("email")
    sub.add_parser("list-users", help="list console users")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    settings.ensure_dirs()
    db = Database(settings.db_path)
    try:
        if args.cmd == "add-user":
            auth.add_user(db, args.email, _prompt_password(), args.role)
            print(f"Created {args.role} {args.email.lower()}")
        elif args.cmd == "set-password":
            auth.set_password(db, args.email, _prompt_password())
            print(f"Password updated for {args.email.lower()}")
        elif args.cmd == "list-users":
            rows = db.all("SELECT email, role, created_at, last_login_at FROM users ORDER BY email")
            if not rows:
                print("No users yet. Create one with: python -m rfq_console.manage add-user <email>")
            for r in rows:
                print(f"{r['email']:40} {r['role']:7} created {r['created_at']}  last login {r['last_login_at'] or '-'}")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
