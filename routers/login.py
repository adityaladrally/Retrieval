from fastapi import APIRouter, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from configparser import ConfigParser
from passlib.context import CryptContext
import os
import json
import time
import logging

router = APIRouter()
templates = Jinja2Templates(directory="templates")

# Password hashing context (bcrypt)

# Prefer PBKDF2-SHA256; keep bcrypt as fallback if you still have old bcrypt hashes
pwd_context = CryptContext(schemes=["pbkdf2_sha256", "bcrypt"], deprecated="auto")
# Security-related defaults (can be overridden via env or config)
MAX_FAILED_ATTEMPTS = int(os.environ.get('MAX_FAILED_ATTEMPTS', 5))
LOCKOUT_SECONDS = int(os.environ.get('LOCKOUT_SECONDS', 300))  # 5 minutes
SESSION_TTL = int(os.environ.get('SESSION_TTL', 3600))  # default 1 hour


def load_allowed_users() -> dict:
    """Load allowed users mapping (username -> password_hash).

    - First checks the environment variable ALLOWED_USERS_JSON (JSON mapping username->bcrypt_hash)
    - Then falls back to config/config.ini [Auth] allowed_users (JSON string)
    If neither exists, raises RuntimeError to avoid keeping plaintext credentials in source.
    """
    env_val = os.environ.get('ALLOWED_USERS_JSON')
    if env_val:
        try:
            return json.loads(env_val)
        except json.JSONDecodeError:
            logging.error('ALLOWED_USERS_JSON is not valid JSON')
            raise

    config = ConfigParser()
    config.read('config/config.ini')
    if config.has_section('Auth') and config.has_option('Auth', 'allowed_users'):
        try:
            return json.loads(config.get('Auth', 'allowed_users'))
        except json.JSONDecodeError:
            logging.error('config.ini [Auth] allowed_users is not valid JSON')
            raise

    raise RuntimeError('No allowed users configured. Set ALLOWED_USERS_JSON env var or add [Auth] allowed_users to config.ini')


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return pwd_context.verify(plain_password, hashed_password)
    except Exception:
        return False


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, error: str = None):
    return templates.TemplateResponse("login.html", {"request": request, "error": error})


@router.post("/login")
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    """Secure login: verifies hashed passwords and implements simple per-session lockout."""
    try:
        # load allowed users (username -> bcrypt-hash)
        allowed_users = load_allowed_users()
    except Exception as e:
        logging.exception('Failed to load allowed users')
        return RedirectResponse(url=f"/login?error=Server+configuration+error", status_code=302)

    # Check lockout state stored in session
    failed = int(request.session.get('failed_attempts', 0))
    locked_until = float(request.session.get('locked_until', 0)) if request.session.get('locked_until') else 0
    now = time.time()
    if locked_until and now < locked_until:
        return RedirectResponse(url=f"/login?error=Too+many+failed+attempts.+Try+again+later", status_code=302)

    hashed = allowed_users.get(username)
    if hashed and verify_password(password, hashed):
        # Successful login
        request.session.clear()
        request.session['user'] = username
        request.session['expiry'] = now + SESSION_TTL
        logging.info('Successful login for user: %s', username)
        return RedirectResponse(url="/get_contacts", status_code=302)

    # Failed login
    failed += 1
    request.session['failed_attempts'] = failed
    if failed >= MAX_FAILED_ATTEMPTS:
        request.session['locked_until'] = now + LOCKOUT_SECONDS
        logging.warning('User %s locked out until %s after %d failed attempts', username, request.session['locked_until'], failed)
        return RedirectResponse(url=f"/login?error=Too+many+failed+attempts.+Try+again+later", status_code=302)

    return RedirectResponse(url="/login?error=Invalid+email+or+password", status_code=302)


@router.post("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login", status_code=302)