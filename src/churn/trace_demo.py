"""Record a synthetic offer-assistant trace in MLflow."""


def main():
    import mlflow

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    experiment = mlflow.set_experiment("retention-assistant")

    @mlflow.trace(span_type="RETRIEVER")
    def retrieve():
        return {"offer_id": "RETENTION_15", "discount_percent": 15, "months": 3}

    @mlflow.trace
    def answer(question):
        offer = retrieve()
        if offer["discount_percent"] > 30:
            raise ValueError("Offer exceeds the discount limit.")
        return {"offer": offer, "generator": "deterministic-mock"}

    answer("Which retention offer is available for this synthetic case?")
    mlflow.flush_trace_async_logging()
    traces = mlflow.search_traces(locations=[experiment.experiment_id], max_results=1)
    if traces.empty or traces.iloc[0]["state"] != "OK":
        raise RuntimeError("The mock assistant trace was not recorded successfully.")
    print(traces[["state", "execution_duration"]].to_string(index=False))


if __name__ == "__main__":
    main()
