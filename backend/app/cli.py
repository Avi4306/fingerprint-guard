"""Operator commands. Run from backend/: python -m app.cli create-user --username admin --role admin"""

from __future__ import annotations

import argparse
import getpass
import sys

from app.database.session import SessionLocal, init_db
from app.services.auth import ROLES, PolicyError, create_user


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create-user", help="Create an account")
    create.add_argument("--username", required=True)
    create.add_argument("--role", required=True, choices=ROLES)

    args = parser.parse_args(argv)
    init_db()

    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Repeat password: "):
        print("Passwords do not match", file=sys.stderr)
        return 1

    with SessionLocal() as db:
        try:
            user = create_user(db, args.username, password, args.role)
        except PolicyError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    print(f"Created {user.role} user '{user.username}'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
