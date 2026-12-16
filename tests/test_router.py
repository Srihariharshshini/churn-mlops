from churn.router import CanaryRouter, bucket


def score(variant, customers):
    return [{"customer_id": row["customer_id"], "variant": variant} for row in customers]


def test_sticky_assignment_preserves_order():
    router = CanaryRouter(25)
    customers = [{"customer_id": f"lab-{i}"} for i in range(100)]
    first = router.route(customers, score)
    assert first == router.route(customers, score)
    assert [row["customer_id"] for row in first] == [row["customer_id"] for row in customers]
    assert all((row["served_by"] == "canary") == (bucket(row["customer_id"]) < 25) for row in first)


def test_canary_rolls_back_after_two_failures_in_twenty_calls():
    router = CanaryRouter(25)
    customer = next({"customer_id": str(i)} for i in range(100) if bucket(str(i)) < 25)

    def fail_canary(variant, customers):
        if variant == "canary":
            raise OSError("simulated unavailable backend")
        return score(variant, customers)

    for _ in range(18):
        assert router.route([customer], score)[0]["served_by"] == "canary"
    for _ in range(2):
        assert router.route([customer], fail_canary)[0]["served_by"] == "champion"

    assert router.percent == 0
    assert router.route([customer], score)[0]["served_by"] == "champion"
