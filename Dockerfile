# syntax=docker/dockerfile:1
FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ app/
COPY config/ config/
COPY main.py .

RUN useradd --create-home --uid 10001 agent
USER agent

# Credentials and endpoints come from the environment (see .env.example).
ENTRYPOINT ["python", "main.py"]
