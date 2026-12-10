import logging
import os
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from secrets import compare_digest
from time import perf_counter
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field

app = FastAPI(title="TelcoNova Churn API")


@app.get("/health")
def health():
    return {"status": "ok"}


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)
    tenure_months: int = Field(ge=0, le=72)
    monthly_charges: float = Field(ge=0)
    total_charges: float | None = Field(default=None, ge=0)
    contract: Literal["month-to-month", "one-year", "two-year"]
    payment_method: str
    internet_service: str
    support_calls: int = Field(ge=0)
    is_senior: Literal[0, 1]


class PredictionRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=1000)


@asynccontextmanager
async def load_model(app: FastAPI):
    model_path = Path("models/model.joblib")
    app.state.model = joblib.load(model_path)
    app.state.model_version = sha256(model_path.read_bytes()).hexdigest()
    yield


app.router.lifespan_context = load_model


def require_api_key(
    supplied: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    expected = os.environ.get("CHURN_API_KEY")
    if not expected:
        raise HTTPException(status_code=503, detail="API key is not configured.")
    if supplied is None or not compare_digest(supplied.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")


@app.post("/predict", dependencies=[Depends(require_api_key)])
def predict(body: PredictionRequest, request: Request):
    customers = pd.DataFrame([customer.model_dump() for customer in body.customers])
    model = request.app.state.model
    probabilities = model.predict_proba(customers)[:, 1]
    decisions = model.predict(customers)

    return {
        "model_version": request.app.state.model_version,
        "predictions": [
            {
                "customer_id": customer.customer_id,
                "churn_probability": float(probability),
                "churn": bool(decision),
            }
            for customer, probability, decision in zip(
                body.customers, probabilities, decisions, strict=True
            )
        ],
    }


@app.get("/model")
def model_info(request: Request):
    return {"model_version": request.app.state.model_version}


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    from uuid import uuid4

    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    request.state.request_id = request_id
    started = perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    route = request.scope.get("route")
    route_path = getattr(route, "path", "unmatched")
    if route_path != "/metrics":
        REQUESTS.labels(request.method, route_path, str(response.status_code)).inc()
        REQUEST_DURATION.labels(request.method, route_path).observe(perf_counter() - started)
    logging.getLogger("churn.api").info(
        "request_id=%r method=%s path=%r status=%s duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        (perf_counter() - started) * 1000,
    )
    return response


METRICS_REGISTRY = CollectorRegistry()
REQUESTS = Counter(
    "churn_http_requests_total",
    "Number of completed HTTP requests",
    ["method", "route", "status"],
    registry=METRICS_REGISTRY,
)
REQUEST_DURATION = Histogram(
    "churn_http_request_duration_seconds",
    "Time spent handling HTTP requests",
    ["method", "route"],
    registry=METRICS_REGISTRY,
)


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(
        content=generate_latest(METRICS_REGISTRY),
        headers={"Content-Type": CONTENT_TYPE_LATEST},
    )
