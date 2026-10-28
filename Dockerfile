FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.lock.txt ./
RUN pip install --disable-pip-version-check -r requirements.lock.txt
COPY babla_bot ./babla_bot
RUN useradd --uid 10001 --create-home bot && mkdir /app/data && chown bot:bot /app/data
USER bot
STOPSIGNAL SIGTERM
ENTRYPOINT ["python", "-m", "babla_bot"]
CMD ["paper"]
