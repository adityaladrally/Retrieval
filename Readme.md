# Retrieval - FastAPI service

This README explains how to run the FastAPI application locally using Hypercorn (the project Dockerfile uses Hypercorn), and how to run it in Docker. Commands are PowerShell-friendly.

## Prerequisites
- Python 3.10
- Docker (for container runs)
- A working `config/config.ini` or environment variables for database / Qdrant / credentials

## Local (virtualenv) — run with Hypercorn

1) Create and activate a virtual environment

```powershell
python -m venv .venv
. .venv\Scripts\Activate.ps1
```

2) Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3) Run with Hypercorn (the Dockerfile uses a similar command)

```powershell
# Run Hypercorn on port 8080 (matches Dockerfile)
hypercorn main:app --bind 0.0.0.0:8080 --reload
```

Open http://localhost:8080/docs to view the API docs.


