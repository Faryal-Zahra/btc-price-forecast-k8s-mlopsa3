"""Locust load test for the BTC forecast API (used to trigger the Kubernetes HPA)."""
from locust import HttpUser, between, task


class ForecastUser(HttpUser):
    wait_time = between(0.0, 0.1)

    @task(4)
    def predict(self):
        self.client.post("/predict", json={"forecast_days": 7})

    @task(1)
    def health(self):
        self.client.get("/health")
