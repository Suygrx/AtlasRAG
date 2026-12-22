"""Generate a new deploy .env without overwriting an existing one."""
import argparse
import os
import re
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admin-phone")
    args = parser.parse_args()
    target = ROOT / ".env"
    if target.exists():
        raise SystemExit(".env already exists; edit it rather than overwrite credentials.")
    phone = args.admin_phone or input("First administrator login phone (11 digits): ").strip()
    if not re.fullmatch(r"1[3-9]\d{9}", phone):
        raise SystemExit("Invalid login phone format.")
    values = {k: "Aa1" + secrets.token_hex(24) for k in (
        "SECRET_KEY", "POSTGRES_PASSWORD", "NEO4J_PASSWORD", "ELASTIC_PASSWORD",
        "MINIO_ROOT_PASSWORD", "ADMIN_PASSWORD")}
    values["ADMIN_PHONE"] = phone
    lines = (ROOT / ".env.example").read_text().splitlines()
    result = [f"{line.split('=', 1)[0]}={values[line.split('=', 1)[0]]}"
              if line.split("=", 1)[0] in values else line for line in lines]
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(result) + "\n")
    print("Created .env. Read ADMIN_PASSWORD locally; configure model endpoints before launch.")

if __name__ == "__main__":
    main()
