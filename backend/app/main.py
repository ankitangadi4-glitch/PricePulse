
"""FastAPI application: auth, products, upload, ML endpoints, reports."""

import io
import os
import time

import jwt
import pandas as pd

from dotenv import load_dotenv
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db, service, reports
from .db import ServiceError


# Project root: pricepulse
ROOT = os.path.dirname(db.BASE)

# Load environment variables from project root.
load_dotenv(os.path.join(ROOT, ".env"))


# Security configuration
SECRET = os.environ.get("SECRET_KEY")

if not SECRET:
    raise RuntimeError(
        "SECRET_KEY is missing. Please configure it in the project root .env file."
    )


SAMPLE = os.path.join(ROOT, "data", "sample_sales.csv")

app = FastAPI(title="PricePulse API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5173"
    ).split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

bearer = HTTPBearer(auto_error=False)


# Database startup
@app.on_event("startup")
def _start():
    db.init_db()


# Service error handler
@app.exception_handler(ServiceError)
async def _svc(_, e: ServiceError):
    return Response(
        content=f'{{"detail":{__import__("json").dumps(e.msg)}}}',
        status_code=e.status,
        media_type="application/json",
    )


# Authentication
def user(c: HTTPAuthorizationCredentials = Depends(bearer)):
    try:
        return jwt.decode(
            c.credentials,
            SECRET,
            algorithms=["HS256"]
        )["sub"]
    except Exception:
        raise HTTPException(
            401,
            "Not authenticated or session expired."
        )


class Login(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class ProductIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    category: str = Field("General", max_length=60)
    cost: float = Field(gt=0)
    current_price: float = Field(gt=0)
    stock: int = Field(ge=0)
    id: int | None = Field(None, gt=0)


class SimIn(BaseModel):
    product_id: int
    price_change_pct: float = Field(ge=-30, le=30)


# Login endpoint
@app.post("/api/auth/login")
def login(b: Login):
    if not db.check_login(b.username, b.password):
        raise HTTPException(
            401,
            "Invalid username or password."
        )

    return {
        "token": jwt.encode(
            {
                "sub": b.username,
                "exp": int(time.time()) + 8 * 3600
            },
            SECRET,
            algorithm="HS256",
        )
    }


# Dashboard and product endpoints
@app.get("/api/dashboard")
def dashboard(_=Depends(user)):
    return service.dashboard()


@app.get("/api/products")
def products(_=Depends(user)):
    return service.products()


@app.post("/api/products", status_code=201)
def add_product(p: ProductIn, _=Depends(user)):
    return service.upsert_product(p.model_dump())


@app.put("/api/products/{pid}")
def edit_product(pid: int, p: ProductIn, _=Depends(user)):
    return service.upsert_product(p.model_dump(), pid)


@app.delete("/api/products/{pid}")
def del_product(pid: int, _=Depends(user)):
    service.delete_product(pid)
    return {"deleted": pid}


# CSV upload
@app.post("/api/upload")
async def upload(file: UploadFile = File(...), _=Depends(user)):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(
            400,
            "Please upload a .csv file."
        )

    raw = await file.read()

    if len(raw) > 50 * 1024 * 1024:
        raise HTTPException(
            413,
            "File too large (max 50 MB)."
        )

    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(
            400,
            f"Could not parse CSV: {e}"
        )

    return db.ingest_csv(df)


# Load sample dataset
@app.post("/api/load-sample")
def load_sample(_=Depends(user)):
    if not os.path.exists(SAMPLE):
        raise HTTPException(
            404,
            "Sample file missing. Run scripts/generate_data.py."
        )

    return db.ingest_csv(pd.read_csv(SAMPLE))


# Machine learning endpoints
@app.post("/api/train")
def train(_=Depends(user)):
    return service.train()


@app.get("/api/model")
def model(_=Depends(user)):
    return service.model_info()


@app.get("/api/products/{pid}/analysis")
def analysis(
    pid: int,
    objective: str = Query(
        "revenue",
        pattern="^(revenue|profit)$"
    ),
    _=Depends(user)
):
    return service.product_analysis(pid, objective)


@app.post("/api/simulate")
def simulate(b: SimIn, _=Depends(user)):
    return service.simulate(
        b.product_id,
        b.price_change_pct
    )


@app.post("/api/products/{pid}/strategies")
def strategies(
    pid: int,
    episodes: int = Query(3000, ge=200, le=20000),
    _=Depends(user)
):
    return service.strategies(pid, episodes)


# Reports
@app.get("/api/report/{kind}")
def report(kind: str, _=Depends(user)):
    d = service.dashboard()
    m = service.model_info()

    if d.get("empty") or not m["trained"]:
        raise HTTPException(
            409,
            "Upload data and train models before exporting reports."
        )

    try:
        if kind == "csv":
            return Response(
                reports.csv_report(d["products"]),
                media_type="text/csv",
                headers={
                    "Content-Disposition":
                    "attachment; filename=pricepulse_report.csv"
                },
            )

        if kind == "pdf":
            return Response(
                reports.pdf_report(d["products"], d["kpis"], m),
                media_type="application/pdf",
                headers={
                    "Content-Disposition":
                    "attachment; filename=pricepulse_report.pdf"
                },
            )

    except ValueError as e:
        raise HTTPException(409, str(e))

    raise HTTPException(
        404,
        "Unknown report type (use csv or pdf)."
    )


# Serve frontend
FRONT = os.path.join(ROOT, "frontend")

if os.path.isdir(FRONT):
    app.mount(
        "/",
        StaticFiles(directory=FRONT, html=True),
        name="frontend"
    )
