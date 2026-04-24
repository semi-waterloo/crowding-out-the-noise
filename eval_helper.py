from collections import abc
import logging
import sys
from typing import Tuple

import numpy as np
from sklearn import metrics
import torch
import torch.nn as nn
from torch.utils import data

import configs
import utils


def get_accuracy(labels: torch.Tensor, outputs: torch.Tensor) -> float:
  if len(labels.shape) == 1:
    pred_classes = torch.argmax(outputs, dim=1)
    acc = (pred_classes == labels).float().mean().item()
  else:
    probs = torch.sigmoid(outputs)
    preds = (probs > 0.5).float()
    acc = 1 - metrics.hamming_loss(labels.detach().cpu(), preds.detach().cpu())
  return acc


def get_hit(outputs, target):
  probs = torch.sigmoid(outputs)
  preds = (probs > 0.5).float()
  return np.mean((preds[:, target] == 1).detach().cpu().int().numpy()).item()


def get_model_outputs(model, data_loader, loss_fn, cfg):
  device = utils.get_device()
  outputs = []
  targets = []
  loss = 0
  data_len = len(data_loader)
  p_bar = utils.get_p_bar(data_len, cfg["args", "disable_pbar"])
  p_bar.set_description("Infer")
  for batch in data_loader:
    with torch.no_grad():
      inputs, labels, _ = [item.to(device) for item in batch]
      logits = model(inputs)

      loss += loss_fn(logits, labels).mean().item()
    targets.append(labels.detach())
    outputs.append(logits.detach())
    p_bar.update(1)

  p_bar.close()
  outputs = torch.cat(outputs)
  targets = torch.cat(targets)
  loss /= data_len
  return targets, outputs, loss


def get_metrics_path(split, state, cfg):
  return utils.get_path(
      cfg,
      "metrics",
      split=split,
      epoch=state.epoch,
      step=state.global_step,
  )


def log_metrics(metrics, split):
  logging.info(f"Split: {split}")
  for key, value in metrics.items():
    if key in ["y_pred", "y_true", "logits"]:
      continue
    if isinstance(value, abc.Iterable) and not isinstance(value, (str, bytes)):
      vl = list(value)
      avg = np.average(vl)
      if len(vl) <= 3:
        logging.info(f"  {key}: [{vl[0]:0.6f}, {vl[1]:0.6f}, {vl[2]:0.6f}] "
                     f"[avg: {avg:0.6f}]")
      else:
        logging.info(f"  {key}: [{vl[0]:0.6f}, {vl[1]:0.6f}, {vl[2]:0.6f} "
                     f"... {len(vl) - 3} more items] [avg: {avg:0.6f}]")
    else:
      logging.info(f"  {key}: {value:0.6f}")


def evaluate(
    model: nn.Module,
    data_loader: data.DataLoader,
    split: str,
    cfg: configs.Configs,
    state: utils.TrainingState,
    loss_fn: nn.Module = None,
    store_outputs: bool = False,
    compressed: bool = False,
    **kwargs,
) -> Tuple[float, float]:
  model.eval()
  # Get model outputs
  targets, logits, loss = get_model_outputs(
      model=model,
      data_loader=data_loader,
      loss_fn=loss_fn,
      cfg=cfg,
  )
  metrics_d = {}
  metrics_d["acc"] = get_accuracy(targets, logits)
  metrics_d.update(**kwargs)

  if store_outputs:
    metrics_d["logits"] = utils.pt_to_np(logits).tolist()
    metrics_d["y_true"] = utils.pt_to_np(targets).tolist()
    metrics_d["y_pred"] = utils.pt_to_np(torch.argmax(logits, dim=1)).tolist()
  metrics_d["loss"] = loss

  # Keep track of metrics.
  metrics_path = get_metrics_path(split, state, cfg)
  if compressed:
    metrics_path += ".gz"
  utils.write_json(metrics_path, metrics_d, compressed=compressed)
  log_metrics(metrics_d, split)


if __name__ == "__main__":
  sys.exit("Intended for import.")
