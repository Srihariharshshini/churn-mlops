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
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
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
    shadow_path = os.environ.get("CHURN_SHADOW_MODEL")
    app.state.shadow_model = joblib.load(shadow_path) if shadow_path else None
    MODEL_INFO.labels(version=app.state.model_version).set(1)
    for label in ("0", "1"):
        PREDICTIONS.labels(label=label)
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


def record_shadow(model, customers, served_decisions, served_probabilities):
    try:
        labels = model.predict(customers)
        probabilities = model.predict_proba(customers)[:, list(model.classes_).index(1)]
        for label, served, probability, served_probability in zip(
            labels, served_decisions, probabilities, served_probabilities, strict=True
        ):
            SHADOW_CUSTOMERS.inc()
            if bool(label) != bool(served):
                SHADOW_DISAGREEMENTS.inc()
            SHADOW_PROBABILITY_DIFFERENCE.observe(abs(float(probability - served_probability)))
    except Exception:
        SHADOW_ERRORS.inc()
        logging.getLogger("churn.api").exception("shadow prediction failed")


@app.post("/predict", dependencies=[Depends(require_api_key)])
def predict(body: PredictionRequest, request: Request, background_tasks: BackgroundTasks):
    customers = pd.DataFrame([customer.model_dump() for customer in body.customers])
    model = request.app.state.model
    probabilities = model.predict_proba(customers)[:, 1]
    decisions = model.predict(customers)
    if request.app.state.shadow_model is not None:
        background_tasks.add_task(
            record_shadow, request.app.state.shadow_model, customers, decisions, probabilities
        )
    for customer, probability, decision in zip(
        body.customers, probabilities, decisions, strict=True
    ):
        PREDICTIONS.labels(label="1" if decision else "0").inc()
        PREDICTION_PROBABILITY.observe(float(probability))
        INPUT_MONTHLY_CHARGES.observe(customer.monthly_charges)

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


PREDICTIONS = Counter(
    "churn_predictions_total",
    "Customer predictions by predicted churn label",
    ["label"],
    registry=METRICS_REGISTRY,
)
PREDICTION_PROBABILITY = Histogram(
    "churn_prediction_probability",
    "Predicted churn probability",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    registry=METRICS_REGISTRY,
)
INPUT_MONTHLY_CHARGES = Histogram(
    "churn_input_monthly_charges",
    "Monthly charges of scored customers",
    buckets=(20, 40, 60, 80, 100, 120, 150, 200),
    registry=METRICS_REGISTRY,
)
MODEL_INFO = Gauge(
    "churn_model_info",
    "Version fingerprint of the loaded model",
    ["version"],
    registry=METRICS_REGISTRY,
)


SHADOW_CUSTOMERS = Counter(
    "churn_shadow_customers_total", "Customers scored in shadow", registry=METRICS_REGISTRY
)
SHADOW_DISAGREEMENTS = Counter(
    "churn_shadow_disagreements_total",
    "Shadow decisions differing from served decisions",
    registry=METRICS_REGISTRY,
)
SHADOW_ERRORS = Counter(
    "churn_shadow_errors_total", "Failed shadow batches", registry=METRICS_REGISTRY
)
SHADOW_PROBABILITY_DIFFERENCE = Histogram(
    "churn_shadow_probability_difference",
    "Absolute shadow probability difference",
    registry=METRICS_REGISTRY,
)
