from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from agents.email_keyword_extractor_agent import EmailKeywordExtractorAgent
from services.qdrant_handler import QdrantHandler
from routers import import_contacts, search, login
from datetime import datetime, timedelta
from starlette.middleware.sessions import SessionMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
import logging
import sys

app = FastAPI(title="Qdrant Contacts API")

origins = [
    "http://localhost:8080",
]


# Configure logging so startup/import-time errors are recorded
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("uvicorn.error")

# Catch and log uncaught exceptions (including those raised during import/startup)
def _handle_uncaught(exc_type, exc_value, exc_tb):
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return
    logger.error("Uncaught exception during startup/import", exc_info=(exc_type, exc_value, exc_tb))

sys.excepthook = _handle_uncaught

# Additional startup event to log initialization steps and errors
@app.on_event("startup")
async def _log_startup():
    try:
        logger.info("Starting Qdrant Contacts API...")
    except Exception as e:
        logger.exception("Error in startup handler: %s", e)

SESSION_EXPIRATION =3600

# Define the session expiration middleware as a class
class SessionExpirationMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        session = request.session
        now = datetime.utcnow()

        # If session exists, check expiration
        if 'last_active' in session:
            last_active = datetime.fromisoformat(session['last_active'])
            if now - last_active > timedelta(seconds=SESSION_EXPIRATION):
                session.clear()  # automatically logout
                if request.url.path != '/login':
                    return RedirectResponse(url='/login')

        # Update last active time for active sessions
        session['last_active'] = now.isoformat()

        response = await call_next(request)
        return response


# Add middleware in the correct order (reverse of execution order)
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(SessionExpirationMiddleware)

app.add_middleware(
    SessionMiddleware,
    secret_key="dad005f8b1d22df8240fc5a3564b4565f2c56fa8e892852c2891b61c1f3c495a",
    max_age=SESSION_EXPIRATION
)

# qdrant = QdrantHandler(embedding_model='BAAI/bge-base-en-v1.5', embedding_type='fastembed')
# email_keyword_agent = EmailKeywordExtractorAgent()

app.include_router(import_contacts.router)
app.include_router(search.router)
app.include_router(login.router)