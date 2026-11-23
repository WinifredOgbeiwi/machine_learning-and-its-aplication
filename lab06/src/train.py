# Lab 6: train CNN from config.yaml + MLflow + checkpoints

import argparse
import os
import random
import time

import mlflow
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class CNN(nn.Module):
  def __init__(self):
    super().__init__()
    self.features = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    )
    self.fc = nn.Linear(32 * 7 * 7, 10)

  def forward(self, x):
    return self.fc(torch.flatten(self.features(x), 1))


def load_config(path):
  return yaml.safe_load(open(path, encoding="utf-8"))


def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)


def get_loaders(cfg, batch_size=None, num_workers=None):
  bs = batch_size if batch_size is not None else cfg["batch_size"]
  nw = num_workers if num_workers is not None else cfg["num_workers"]
  root = os.path.join(os.path.dirname(__file__), "..", cfg["data_dir"])
  tfm = transforms.Compose([
      transforms.ToTensor(),
      transforms.Normalize((0.2860,), (0.3530,)),
  ])
  full = datasets.FashionMNIST(root, train=True, download=True, transform=tfm)
  test = datasets.FashionMNIST(root, train=False, download=True, transform=tfm)
  idx = torch.randperm(len(full), generator=torch.Generator().manual_seed(cfg["seed"]))
  train = Subset(full, idx[:55000].tolist())
  val = Subset(full, idx[55000:].tolist())
  return (
      DataLoader(train, batch_size=bs, shuffle=True, num_workers=nw),
      DataLoader(val, batch_size=bs, num_workers=nw),
      DataLoader(test, batch_size=bs, num_workers=nw),
  )


def evaluate(model, loader, device):
  model.eval()
  correct = total = 0
  with torch.no_grad():
    for x, y in loader:
      x, y = x.to(device), y.to(device)
      correct += (model(x).argmax(1) == y).sum().item()
      total += y.size(0)
  return correct / total


def make_opt(model, cfg):
  if cfg["optimizer"].lower() == "sgd":
    return torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg.get("momentum", 0.9))
  return torch.optim.Adam(model.parameters(), lr=cfg["lr"])


def make_sched(opt, cfg):
  name = str(cfg.get("scheduler") or "").lower()
  if name in ("", "null", "none"):
    return None
  if name == "steplr":
    return torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.5)
  if name == "cosineannealinglr":
    return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
  if name == "reducelronplateau":
    return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
  raise ValueError(name)


def train_loop(cfg, resume_path=None, stop_after_epoch=None, run_name=None):
  set_seed(cfg["seed"])
  device = torch.device(cfg.get("device", "cpu"))
  model = CNN().to(device)
  train_loader, val_loader, test_loader = get_loaders(cfg)
  opt = make_opt(model, cfg)
  sched = make_sched(opt, cfg)
  loss_fn = nn.CrossEntropyLoss()
  accum = max(1, int(cfg.get("grad_accum_steps", 1)))

  root = os.path.join(os.path.dirname(__file__), "..")
  ckpt_path = os.path.join(root, cfg["checkpoint_dir"], cfg["checkpoint_name"])
  os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)

  start, history = 1, {"train_loss": [], "val_acc": [], "lr": []}
  if resume_path:
    ckpt = torch.load(resume_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    opt.load_state_dict(ckpt["optimizer"])
    if sched is not None and ckpt.get("scheduler"):
      sched.load_state_dict(ckpt["scheduler"])
    start = ckpt["epoch"] + 1
    history = ckpt.get("history", history)

  os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
  uri = cfg.get("mlflow_tracking_uri", "mlruns")
  if "://" not in str(uri):
    uri = os.path.join(root, uri)
  mlflow.set_tracking_uri(uri)
  mlflow.set_experiment(cfg.get("mlflow_experiment", "lab06"))
  mlflow.start_run(run_name=run_name)
  mlflow.log_params({k: str(v) for k, v in cfg.items()})

  t0, samples = time.perf_counter(), 0
  for epoch in range(start, cfg["epochs"] + 1):
    model.train()
    running = n = 0
    opt.zero_grad()
    for step, (x, y) in enumerate(train_loader, 1):
      x, y = x.to(device), y.to(device)
      loss = loss_fn(model(x), y) / accum
      loss.backward()
      if step % accum == 0:
        opt.step()
        opt.zero_grad()
      running += loss.item() * accum * y.size(0)
      n += y.size(0)
      samples += y.size(0)
    if len(train_loader) % accum:
      opt.step()
      opt.zero_grad()

    train_loss = running / max(n, 1)
    val_acc = evaluate(model, val_loader, device)
    lr = opt.param_groups[0]["lr"]
    history["train_loss"].append(train_loss)
    history["val_acc"].append(val_acc)
    history["lr"].append(lr)

    if sched is not None:
      sched.step(val_acc) if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau) else sched.step()

    torch.save({
        "epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
        "scheduler": None if sched is None else sched.state_dict(), "history": history,
    }, ckpt_path)
    mlflow.log_metrics({"train_loss": train_loss, "val_acc": val_acc, "lr": lr}, step=epoch)
    print(f"epoch {epoch} loss={train_loss:.4f} val={val_acc:.4f}")
    if stop_after_epoch and epoch >= stop_after_epoch:
      break

  elapsed = time.perf_counter() - t0
  test_acc = evaluate(model, test_loader, device)
  result = {
      "test_acc": test_acc,
      "val_acc": history["val_acc"][-1],
      "throughput_samples_s": samples / elapsed,
      "history": history,
      "checkpoint": ckpt_path,
  }
  mlflow.log_metrics({"test_acc": test_acc, "throughput_samples_s": result["throughput_samples_s"]})
  mlflow.log_artifact(ckpt_path)
  mlflow.end_run()
  return result


if __name__ == "__main__":
  p = argparse.ArgumentParser()
  p.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "config.yaml"))
  p.add_argument("--resume", default=None)
  args = p.parse_args()
  print("test_acc", train_loop(load_config(args.config), resume_path=args.resume)["test_acc"])
