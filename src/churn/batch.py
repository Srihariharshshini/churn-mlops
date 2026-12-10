import argparse
import csv
from pathlib import Path

import joblib
import pandas as pd
from pydantic import ValidationError

from churn.api import Customer


def score_csv(source: Path, predictions: Path, quarantine: Path) -> None:
    if len({path.resolve() for path in (source, predictions, quarantine)}) != 3:
        raise ValueError("Use separate paths for the input and both output files.")

    accepted = []
    rejected = []

    with source.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        required = {name for name, field in Customer.model_fields.items() if field.is_required()}
        missing = required.difference(columns)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        for row_number, row in enumerate(reader, start=1):
            values = dict(row)
            senior = values.get("is_senior")
            if senior in ("0", "1"):
                values["is_senior"] = int(senior)
            if values.get("total_charges") == "":
                values["total_charges"] = None

            try:
                accepted.append(Customer.model_validate(values))
            except ValidationError as error:
                reason = "; ".join(
                    f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in error.errors()
                )
                rejected.append(
                    {
                        **row,
                        "row_number": row_number,
                        "reason": reason,
                    }
                )

    scores = []
    if accepted:
        model = joblib.load("models/model.joblib")
        frame = pd.DataFrame([customer.model_dump() for customer in accepted])
        probabilities = model.predict_proba(frame)[:, 1]
        decisions = model.predict(frame)
        scores = [
            {
                "customer_id": customer.customer_id,
                "churn_probability": float(probability),
                "churn": bool(decision),
            }
            for customer, probability, decision in zip(
                accepted, probabilities, decisions, strict=True
            )
        ]

    with predictions.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["customer_id", "churn_probability", "churn"])
        writer.writeheader()
        writer.writerows(scores)

    with quarantine.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=[*columns, "row_number", "reason"], extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rejected)

    print(f"Scored: {len(scores)} | Quarantined: {len(rejected)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score customers from a CSV file.")
    parser.add_argument("source", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("quarantine", type=Path)
    args = parser.parse_args()
    score_csv(args.source, args.predictions, args.quarantine)


if __name__ == "__main__":
    main()
