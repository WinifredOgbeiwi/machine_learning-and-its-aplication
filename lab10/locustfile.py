import numpy as np
from locust import HttpUser, between, task

class PredictUser(HttpUser):
  wait_time = between(0.01, 0.05)

  def on_start(self):
    rng = np.random.default_rng()
    self._img = rng.random((28, 28), dtype=np.float32).tolist()

  @task(5)
  def predict(self):
    self.client.post("/predict", json={"image": self._img})

  @task(1)
  def health(self):
    self.client.get("/health")
