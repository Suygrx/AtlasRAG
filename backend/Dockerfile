FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml requirements-deploy.lock ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements-deploy.lock && pip install --no-cache-dir --no-deps . && pip check
COPY alembic ./alembic
COPY alembic.ini serve.py deploy_init.py deploy_smoke.py ./
RUN groupadd --gid 10001 atlasrag && useradd --uid 10001 --gid 10001 --create-home atlasrag \
    && mkdir -p /app/src/data && chown -R atlasrag:atlasrag /app/src/data
ENV PYTHONPATH=/app/src
USER 10001:10001
EXPOSE 8080
CMD ["python", "serve.py", "--host", "0.0.0.0"]
