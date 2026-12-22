"""One-time database migration and safe first-admin bootstrap for Compose."""
import asyncio
import base64
import os
import subprocess
import time
import urllib.request

from app.core.config import get_settings
from app.db.postgres import async_session, engine
from app.models.user import User
from app.services.user_service import UserService, SUPER_ADMIN_ROLES, normalize_phone, validate_password
from sqlalchemy import select

def wait_http(name, url, auth=None):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            request = urllib.request.Request(url, headers=auth or {})
            with urllib.request.urlopen(request, timeout=5) as response:
                if response.status == 200:
                    print(f"{name}: ready", flush=True)
                    return
        except OSError:
            time.sleep(2)
    raise RuntimeError(f"{name}: readiness timeout")

async def bootstrap():
    phone = normalize_phone(os.environ["ADMIN_PHONE"])
    password = os.environ["ADMIN_PASSWORD"]
    validate_password(password)
    async with async_session() as session:
        service = UserService(session)
        admins = (await session.scalars(select(User).where(
            User.deleted_at.is_(None), User.status == "active",
            User.roles.contains(["super_admin"])
        ))).all()
        existing = await service.get_by_phone(phone)
        if admins:
            if existing is None or "super_admin" not in (existing.roles or []) or existing.status != "active":
                raise RuntimeError("An active administrator exists. Refusing to create/replace one automatically.")
            print("Existing administrator retained; password unchanged.", flush=True)
        elif existing:
            raise RuntimeError("Configured phone already belongs to a non-admin account; refusing promotion.")
        else:
            await service.create(phone=phone, password=password, roles=SUPER_ADMIN_ROLES,
                                 display_name="超级管理员", is_system=True)
            print("Created first administrator.", flush=True)
    await engine.dispose()

def main():
    settings = get_settings()
    if len(settings.secret_key) < 32 or settings.secret_key == "change-me-in-production":
        raise RuntimeError("SECRET_KEY must be a fresh random value of at least 32 characters.")
    normalize_phone(os.environ["ADMIN_PHONE"])
    validate_password(os.environ["ADMIN_PASSWORD"])
    wait_http("Qdrant", f"http://{settings.qdrant_host}:{settings.qdrant_port}/readyz")
    auth = base64.b64encode(f"{settings.es_user}:{settings.es_password}".encode()).decode()
    wait_http("Elasticsearch", f"{settings.es_host}/_cluster/health?wait_for_status=yellow&timeout=5s",
              {"Authorization": "Basic " + auth})
    wait_http("MinIO", f"http://{settings.minio_endpoint}/minio/health/ready")
    subprocess.run(["alembic", "upgrade", "head"], check=True)
    asyncio.run(bootstrap())

if __name__ == "__main__":
    main()
