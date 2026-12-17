"""Rebuild a lost accounts.json from the local registration database."""

from __future__ import annotations

import argparse
import base64
import binascii
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile


def _token_exp(token: str) -> int:
    try:
        encoded = token.split(".")[1]
        payload = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
        return int(payload.get("exp") or 0)
    except (IndexError, ValueError, TypeError, binascii.Error):
        return 0


def _plan_type(token: str) -> str:
    try:
        encoded = token.split(".")[1]
        payload = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
        auth = payload.get("https://api.openai.com/auth") or {}
        plan = str(auth.get("chatgpt_plan_type") or "free").lower()
        return plan if plan in {"free", "plus", "team", "pro"} else "free"
    except (IndexError, ValueError, TypeError, binascii.Error):
        return "free"


def rebuild(database: Path, prior_snapshot: Path) -> tuple[list[dict[str, object]], int]:
    prior = json.loads(prior_snapshot.read_text(encoding="utf-8"))
    if not isinstance(prior, list):
        raise ValueError("prior snapshot must contain a list")
    prior_by_email = {
        str(item.get("email") or "").lower(): item
        for item in prior if isinstance(item, dict) and item.get("email")
    }

    connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT email, access_token, refresh_token, id_token, password, created_at "
            "FROM registered WHERE access_token IS NOT NULL AND access_token != ''"
        ).fetchall()
    finally:
        connection.close()

    accounts: list[dict[str, object]] = []
    matched_prior = 0
    emails: set[str] = set()
    now = int(datetime.now(timezone.utc).timestamp())
    for email, token, refresh_token, id_token, password, created_at in rows:
        normalized_email = str(email or "").strip().lower()
        if not normalized_email or normalized_email in emails:
            continue
        emails.add(normalized_email)
        previous = prior_by_email.get(normalized_email)
        if previous:
            matched_prior += 1
        account = dict(previous or {})
        selected_token = str(token)
        if previous and _token_exp(str(previous.get("access_token") or "")) > _token_exp(selected_token):
            selected_token = str(previous["access_token"])
        account.update({
            "email": normalized_email,
            "access_token": selected_token,
            "type": _plan_type(selected_token),
            "source_type": str(account.get("source_type") or "oauth_login"),
            "status": str(account.get("status") or "正常"),
            "quota": int(account.get("quota") if account.get("quota") is not None else 1),
            "created_at": account.get("created_at") or datetime.fromtimestamp(
                float(created_at or 0), timezone.utc
            ).strftime("%Y-%m-%d %H:%M:%S"),
        })
        if refresh_token and not account.get("refresh_token"):
            account["refresh_token"] = str(refresh_token)
        if id_token and not account.get("id_token"):
            account["id_token"] = str(id_token)
        if password and not account.get("password"):
            account["password"] = str(password)
        if (
            _token_exp(selected_token) <= now
            and not account.get("refresh_token")
            and account.get("status") == "正常"
        ):
            account["status"] = "异常"
        accounts.append(account)

    for email, previous in prior_by_email.items():
        if email not in emails and previous.get("access_token"):
            accounts.append(dict(previous))
    return accounts, matched_prior


def _write_atomic(path: Path, accounts: list[dict[str, object]], backup_existing: Path | None = None) -> None:
    if path.exists() and path.stat().st_size:
        if backup_existing is None:
            raise ValueError(f"refusing to overwrite nonempty {path} without --backup-existing")
        if backup_existing.exists():
            raise ValueError(f"refusing to overwrite existing backup {backup_existing}")
        shutil.copy2(path, backup_existing)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(accounts, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commit", action="store_true")
    parser.add_argument("--backup-existing", type=Path)
    args = parser.parse_args()
    accounts, matched_prior = rebuild(args.database, args.prior)
    report = {
        "accounts": len(accounts),
        "matched_prior": matched_prior,
        "plan_types": dict(Counter(str(account.get("type") or "") for account in accounts)),
        "with_password": sum(bool(account.get("password")) for account in accounts),
        "expired_without_refresh": sum(
            account.get("status") == "异常" and not account.get("refresh_token")
            for account in accounts
        ),
        "committed": args.commit,
    }
    if args.commit:
        _write_atomic(args.output, accounts, args.backup_existing)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
