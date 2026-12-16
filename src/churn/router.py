"""Local two-model canary router with sticky assignment and a rollback guardrail."""

import hashlib
import json
import os
from collections import deque
from threading import Lock
from urllib.request import Request, urlopen

from fastapi import Depends, FastAPI, HTTPException
from fastapi import Request as IncomingRequest
from pydantic import BaseModel, Field

from churn.api import PredictionRequest, require_api_key


def bucket(customer_id: str) -> int:
    return int(hashlib.sha256(customer_id.encode()).hexdigest(), 16) % 100


class CanaryRouter:
    def __init__(self, percent: int = 0):
        self.percent = percent
        self.outcomes: deque[bool] = deque(maxlen=50)
        self.lock = Lock()

    def set_percent(self, percent: int) -> None:
        if not 0 <= percent <= 100:
            raise ValueError("Percentage must be between 0 and 100.")
        with self.lock:
            self.percent = percent
            self.outcomes.clear()

    def route(self, customers, score):
        with self.lock:
            percent = self.percent
        stable = []
        canary = []
        for index, row in enumerate(customers):
            group = canary if bucket(row["customer_id"]) < percent else stable
            group.append((index, row))

        ordered = [None] * len(customers)
        for variant, group in (("champion", stable), ("canary", canary)):
            if not group:
                continue
            batch = [row for _, row in group]
            served = variant
            if variant == "canary":
                try:
                    predictions = score("canary", batch)
                    succeeded = True
                except (OSError, ValueError, RuntimeError):
                    succeeded = False
                with self.lock:
                    if self.percent == percent:
                        self.outcomes.append(succeeded)
                        if (
                            len(self.outcomes) >= 20
                            and self.outcomes.count(False) / len(self.outcomes) > 0.05
                        ):
                            self.percent = 0
                if not succeeded:
                    served = "champion"
                    predictions = score(served, batch)
            else:
                predictions = score(served, batch)
            for (index, _), prediction in zip(group, predictions, strict=True):
                ordered[index] = {**prediction, "served_by": served}
        return ordered


class CanarySettings(BaseModel):
    percent: int = Field(ge=0, le=100)


router = CanaryRouter()
app = FastAPI(title="TelcoNova Lab Canary Router")


@app.put("/router/canary", dependencies=[Depends(require_api_key)])
def configure(settings: CanarySettings):
    router.set_percent(settings.percent)
    return {"percent": settings.percent}


@app.post("/predict", dependencies=[Depends(require_api_key)])
def predict(body: PredictionRequest, request: IncomingRequest):
    def score(variant, customers):
        endpoint = os.environ.get(f"CHURN_{variant.upper()}_URL")
        if not endpoint:
            raise RuntimeError(f"No {variant} URL configured.")
        outbound = Request(
            endpoint.rstrip("/") + "/predict",
            data=json.dumps({"customers": customers}).encode(),
            headers={
                "Content-Type": "application/json",
                "X-API-Key": request.headers["X-API-Key"],
            },
            method="POST",
        )
        with urlopen(outbound, timeout=5) as response:
            result = json.load(response)["predictions"]
        if [row["customer_id"] for row in result] != [row["customer_id"] for row in customers]:
            raise RuntimeError("Backend returned unexpected customer IDs.")
        return result

    try:
        predictions = router.route([row.model_dump() for row in body.customers], score)
    except (OSError, ValueError, RuntimeError) as error:
        raise HTTPException(status_code=502, detail="Prediction backend unavailable.") from error
    return {"predictions": predictions, "canary_percent": router.percent}
