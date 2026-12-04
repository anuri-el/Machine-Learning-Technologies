import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

BASE = Path(__file__).parent
META = json.loads((BASE / "metadata.json").read_text(encoding="utf-8"))
FEATURES = META["features"]
NUMERIC = META["numeric"]
CATEGORICAL = META["categorical"]
QUALITY = ["Po", "Fa", "TA", "Gd", "Ex"]
ALLOWED = {c: set(v) for c, v in META["categories"].items()}
for q in ("ExterQual", "KitchenQual", "BsmtQual"):
    ALLOWED[q] |= set(QUALITY)
ALLOWED["CentralAir"] |= {"Y", "N"}


# 1. Request / Validation
class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    MSSubClass: int = Field(..., description="building type code")
    LotArea: float = Field(..., gt=0, le=1_000_000, description="lot area, sq ft")
    OverallQual: int = Field(..., ge=1, le=10, description="overall quality 1-10")
    YearBuilt: int = Field(..., ge=1800, le=2030, description="year built")
    GrLivArea: float = Field(..., gt=0, le=20_000, description="living area, sq ft")
    TotalBsmtSF: float = Field(..., ge=0, le=20_000, description="basement area, sq ft")
    GarageCars: int = Field(..., ge=0, le=6, description="garage capacity, cars")
    LotFrontage: Optional[float] = Field(None, ge=0, le=1000)
    MasVnrArea: Optional[float] = Field(None, ge=0, le=5000)
    Neighborhood: str
    ExterQual: str
    KitchenQual: str
    BsmtQual: Optional[str] = None
    CentralAir: str
    HouseStyle: str

    @field_validator("MSSubClass")
    @classmethod
    def check_subclass(cls, v):
        if str(v) not in ALLOWED["MSSubClass"]:
            raise ValueError("allowed codes: " + ", ".join(sorted(ALLOWED["MSSubClass"], key=int)))
        return v

    @field_validator("Neighborhood", "ExterQual", "KitchenQual", "BsmtQual", "CentralAir", "HouseStyle")
    @classmethod
    def check_category(cls, v, info):
        if v is not None and v not in ALLOWED[info.field_name]:
            raise ValueError("allowed values: " + ", ".join(sorted(ALLOWED[info.field_name])))
        return v


class PredictResponse(BaseModel):
    prediction: float
    currency: str
    model_version: str
    inference_ms: float


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: List[HouseFeatures] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: List[float]
    n: int
    model_version: str
    inference_ms: float


# 2. Preprocessing
def to_frame(items):
    df = pd.DataFrame([i.model_dump() for i in items])[FEATURES]
    for c in NUMERIC:
        df[c] = df[c].astype(float)
    df["MSSubClass"] = df["MSSubClass"].astype(str)
    for c in CATEGORICAL:
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df


# 3. Inference
def run_inference(model, df):
    t0 = time.perf_counter()
    pred = model.predict(df)
    return pred, (time.perf_counter() - t0) * 1000.0


# 4. Postprocessing
def postprocess(pred):
    return [round(float(max(p, 0.0)), 2) for p in pred]


# application
@asynccontextmanager
async def lifespan(app):
    t0 = time.perf_counter()
    app.state.model = joblib.load(BASE / "model.joblib")
    app.state.load_time_s = time.perf_counter() - t0
    if os.environ.get("WARMUP") == "1":
        run_inference(app.state.model, to_frame([HouseFeatures(**META["example"])]))
    yield


app = FastAPI(title="House price service", version=META["model_version"], lifespan=lifespan)


@app.middleware("http")
async def add_timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.3f}"
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request, exc):
    details = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body", "message": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "validation_error", "details": details})


@app.get("/health")
def health():
    return {"status": "ok", "model_version": META["model_version"],
            "model_load_time_s": app.state.load_time_s, "features": FEATURES}


def predict_items(items):
    try:
        df = to_frame(items)
        pred, ms = run_inference(app.state.model, df)
        return postprocess(pred), ms
    except Exception as exc:
        raise HTTPException(status_code=500, detail="inference_error: " + type(exc).__name__)


@app.post("/predict", response_model=PredictResponse)
def predict(item: HouseFeatures):
    preds, ms = predict_items([item])
    return PredictResponse(prediction=preds[0], currency=META["currency"],
                           model_version=META["model_version"], inference_ms=round(ms, 3))


@app.post("/predict_batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    preds, ms = predict_items(req.instances)
    return BatchResponse(predictions=preds, n=len(preds), model_version=META["model_version"],
                         inference_ms=round(ms, 3))