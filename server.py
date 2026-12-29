from fastapi import Depends, FastAPI, Request, UploadFile, File, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_simple import SimpleRAG, read_pdf
from decisions import GuardUnavailable
from auth import User, auth_mode, current_user
import db
import os
import shutil
import time
import psycopg
import boto3
from botocore.exceptions import BotoCoreError, ClientError
from google.genai import errors as genai_errors

app = FastAPI()

# ✅ Correct CORS (no credentials)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_origin_regex=".*",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = SimpleRAG()

# Read after SimpleRAG(), which loads .env. A bad or incomplete setup stops the server here.
if auth_mode() == "required":
    for name in ("SUPABASE_URL", "DATABASE_URL"):
        if not os.getenv(name):
            raise RuntimeError(f"AUTH_MODE=required needs {name}")
print(f"AUTH_MODE={auth_mode()}")

UPLOAD_DIR = os.getenv("UPLOAD_DIR", "documents")
os.makedirs(UPLOAD_DIR, exist_ok=True)

class AskRequest(BaseModel):
    question: str


@app.middleware("http")
async def log_request(request: Request, call_next):
    """One usage_events row per API request (ADR-10). A failed write never fails the request."""
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = getattr(route, "path", None)
        if auth_mode() == "required" and request.method != "OPTIONS" and path not in (None, "/"):
            ms = int((time.perf_counter() - start) * 1000)
            try:
                await run_in_threadpool(db.record_event, getattr(request.state, "user_id", None),
                                        path, status, ms)
            except Exception as e:
                print("usage event not written:", e)


def question_user(user: User = Depends(current_user)) -> User:
    """A signed-in user with a question left today (ADR-12)."""
    if auth_mode() == "required":
        try:
            allowed = db.take_question(user.id, int(os.getenv("DAILY_QUESTION_LIMIT", "20")))
        except psycopg.Error as e:
            print("take_question failed:", e)
            raise HTTPException(status_code=503, detail="Database unavailable")
        if not allowed:
            raise HTTPException(status_code=429, detail="Daily question limit reached")
    return user


def database(call, *args):
    """Run a db function; an unreachable database is a 503."""
    try:
        return call(*args)
    except psycopg.Error as e:
        print(f"{call.__name__} failed:", e)
        raise HTTPException(status_code=503, detail="Database unavailable")


@app.get("/me")
def me(user: User = Depends(current_user)):
    return {"user_id": user.id, "email": user.email}


@app.post("/upload")
def upload(file: UploadFile = File(...), user: User = Depends(current_user)):
    print("UPLOAD STARTED:", file.filename)

    safe_name = os.path.basename(file.filename.replace("\\", "/"))
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid filename")

    if not safe_name.lower().endswith((".pdf", ".txt", ".md")):
        raise HTTPException(status_code=400, detail="Unsupported file type")

    record = auth_mode() == "required"
    if record:
        database(db.start_document, user.id, safe_name)
    try:
        chunks = index_file(file, safe_name, user.id)
    except Exception:
        if record:
            try:
                db.finish_document(user.id, safe_name, "failed", 0)
            except psycopg.Error as e:
                print("could not mark document failed:", e)
        raise
    if record:
        database(db.finish_document, user.id, safe_name, "ready", chunks)

    return {"status": "indexed", "file": safe_name}


def index_file(file: UploadFile, safe_name: str, owner_id: str) -> int:
    folder = os.path.join(UPLOAD_DIR, owner_id)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, safe_name)

    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    if safe_name.lower().endswith(".pdf"):
        text = read_pdf(path)
    else:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

    # Optional S3 backup
    s3_bucket = os.getenv("S3_BUCKET")
    if s3_bucket:
        s3_prefix = os.getenv("S3_PREFIX", "").strip("/")
        key = f"{s3_prefix + '/' if s3_prefix else ''}users/{owner_id}/{safe_name}"
        try:
            s3 = boto3.client(
                "s3",
                region_name=os.getenv("AWS_REGION"),
                aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
                aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            )
            s3.upload_file(
                Filename=path,
                Bucket=s3_bucket,
                Key=key,
                ExtraArgs={"ACL": "private", "ServerSideEncryption": "AES256"},
            )
            print(f"Uploaded to S3: s3://{s3_bucket}/{key}")
        except (BotoCoreError, ClientError) as e:
            print(f"S3 upload failed: {e}")
            raise HTTPException(status_code=500, detail="S3 upload failed")

    try:
        return rag.ingest_text(text, source=safe_name, owner_id=owner_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except genai_errors.APIError as e:
        if e.code == 429:
            raise HTTPException(
                status_code=429,
                detail="Gemini embedding quota exceeded. Add billing or wait and retry.",
            )
        raise HTTPException(status_code=500, detail=f"Embedding failed: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {e}")


@app.post("/ask")
def ask(req: AskRequest, user: User = Depends(question_user)):
    return {"answer": rag.ask(req.question, user.id)}


@app.post("/ask/guarded")
def ask_guarded(req: AskRequest, user: User = Depends(question_user)):
    try:
        return rag.ask_guarded(req.question, user.id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except GuardUnavailable:
        raise HTTPException(status_code=503, detail="Guardrail unavailable")
    except Exception as e:
        print("ask_guarded upstream failure:", e)
        raise HTTPException(status_code=502, detail="Upstream model call failed")


@app.post("/ask/verified")
def ask_verified(req: AskRequest, user: User = Depends(question_user)):
    """
    Chain-of-Verification variant: slower (3-4 Gemini calls) but flags
    when the answer makes claims the retrieved context doesn't support.
    Use for high-stakes queries where hallucination cost is high.
    """
    return rag.ask_verified(req.question, user.id)


@app.get("/")
def health():
    return {"status": "ok","message": "RAG server running"}


@app.get("/sources")
def list_sources(user: User = Depends(current_user)):
    if auth_mode() == "required":
        return {"sources": database(db.list_documents, user.id)}
    return {"sources": rag.list_sources(user.id)}
 
