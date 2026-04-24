#!/usr/bin/env python3

import argparse
import collections
import functools
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import opacus
import opacus.validators
import torch
from torch import optim
from torch.func import functional_call
from torch.func import grad
from torch.func import vmap
import torch.nn as nn
from torch.utils import data

import configs
import data_handler
import eval_helper
import network
import utils

utils.suppress_warnings()
utils.setup_logging()

# Default configurations.
_CFG = {
    "seed": 42,
    # Sets experiment ID.
    "experiment": utils.get_current_ts(),
    "data": {
        "dataset": "MNIST",
        "resize": 32,
        "train_transform": None,
        "test_transform": None,
        "input_channels": 1,
        "norm_mean": (0.1307),
        "norm_std": (0.3081),
        "n_classes": 10,
        "save_images": False,
        "shuffle_train": True,
        "debug_size": 64,
        "balance": True,
    },
    "model": {
        # Whatever name of model pytorch supports:
        # https://pytorch.org/vision/main/models/resnet.html
        "name": "resnet18",
        # Replace batch norm with group norm.
        "replace_bn_with_gn": False,
        # Remove last layer.
        "remove_last": False,
        "distilbert_cfgs": {
            "from_pretrained": True,
            "attn_implementation": "sdpa",
            "freeze_layers": False,
        }
    },
    "train": {
        "epochs": 30,
        "batch_size": 196,
        "optimizer": {
            "name": "SGD",
            "kwargs": {
                "lr": 0.1,
                "momentum": 0.9,
                "weight_decay": 5e-4,
            },
        },
        "lr_schedule": {
            "schedule": "linear",
            "kwargs": {
                "target_lr": 0.01,
                "target_epoch": 10,
            },
        },
        "loss": {
            "name": "CrossEntropyLoss",
            "kwargs": {
                "reduction": "none",
            },
        },
        "eval_at": [1, 5, 10, 15, 20, 25, 30],
        "save_at": [],
        "per_sample_grad_norms": False,
        "store_outputs": False,
    },
    "path": {
        "prefix": "runs",
        "checkpoint": "{experiment}/checkpoints/checkpoint_{step}_{epoch}.pth",
        "writer": "{experiment}/writer",
        "metrics": "{experiment}/metrics/{split}/metrics_{step}_{epoch}.json",
        "image": "{experiment}/images/{split}/{label}/image_{idx}.png",
        "configs": "{experiment}/configs.pkl",
        "resume_from": "",
        "data_dir": "data"
    },
    "signal_cfgs": {
        # Type of signal that is to be inserted in the image.
        # "patch": updates a patch of pixel at given position
        # "pattern": alters an image with spaced pattern across spatial dimension.
        "strategy": None,
        # Percent of modified data.
        "percent": 0.5,
        # The target class.
        "target": 8,
        "pattern": {
            "sub_size": 2,
            "coord": (0, 0),
            "offset": 2
        },
        "patch": {
            # modifies the magnitude of pixel by `offset`.
            "offset": 100,
            # the height and width of patch.
            "window_size": 10,
            # location of patch on the image where (0, 0) is the top-left and
            # (1, 1) is the bottom right.
            "frac": (0.2, 0.2),
        },
        "column": {
            "offset": 50,
            "index": 10,
        },
        # Whether to change features only or both feature and label.
        "feature_only": False,
    },
    "dp_cfgs": {
        "use_dp": False,
        "target_epsilon": 3.0,
        "max_grad_norm": 1.0,
        "target_delta": 1e-5,
        # If given this will be preferred over the combination of
        # (target epsilon, epoch) and will be ran for "epochs".
        "noise_multiplier": None,
    },
}

_TYPE = {
    "seed": int,
    "experiment": str,
    "data": {
        "dataset": str,
        "resize": int,
        "train_transform": List[Dict[str, Any]],
        "test_transform": List[Dict[str, Any]],
        "input_channels": int,
        "norm_mean": List[float],
        "norm_std": List[float],
        "n_classes": int,
        "save_images": bool,
        "shuffle_train": bool,
        "debug_size": int,
        "balance": bool,
    },
    "model": {
        "name": str,
        "replace_bn_with_gn": bool,
        "remove_last": bool,
        "distilbert_cfgs": {
            "from_pretrained": bool,
            "attn_implementation": str,
            "freeze_layers": bool,
        }
    },
    "train": {
        "epochs": int,
        "optimizer": {
            "name": str,
            "kwargs": Dict[str, Any],
        },
        "lr_schedule": {
            "schedule": str,
            "kwargs": Dict[str, Any],
        },
        "batch_size": int,
        "loss": {
            "name": str,
            "kwargs": Dict[str, Any]
        },
        "eval_at": List[int],
        "save_at": List[int],
        "per_sample_grad_norms": bool,
        "store_outputs": bool,
    },
    "path": {
        "prefix": str,
        "checkpoint": str,
        "writer": str,
        "metrics": str,
        "image": str,
        "configs": str,
        "resume_from": str,
        "data_dir": str,
    },
    "signal_cfgs": {
        "strategy": str,
        "percent": float,
        "target": int,
        "pattern": {
            "sub_size": int,
            "coord": Tuple[int, int],
            "offset": int
        },
        "patch": {
            "offset": int,
            "window_size": int,
            "frac": Tuple[float, float]
        },
        "column": {
            "offset": int,
            "index": int,
        },
        "feature_only": bool,
    },
    "dp_cfgs": {
        "use_dp": bool,
        "target_epsilon": float,
        "max_grad_norm": float,
        "target_delta": float,
        "noise_multiplier": float,
    },
}


def parse_args():
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--debug",
      action="store_true",
      help="toggles debug mode",
  )
  parser.add_argument(
      "--disable_pbar",
      action="store_true",
      help="Disable progress bar.",
  )
  parser.add_argument(
      "--configs",
      type=str,
      help="path to the configs",
  )
  return parser.parse_known_args()


def get_epsilon(privacy_engine, cfg):
  if cfg["dp_cfgs", "noise_multiplier"] == 0:
    return None
  delta = cfg["dp_cfgs", "target_delta"]
  return privacy_engine.accountant.get_epsilon(delta=delta)


class GradientNormComputer:
  """Handles per-sample gradient norm computation."""

  def __init__(self, model: nn.Module, cfg: configs.Configs):
    self.model = model
    self.cfg = cfg
    self.params = {name: p for name, p in model.named_parameters()}
    self.buffers = {name: b for name, b in model.named_buffers()}

    # Set up functional gradient computation
    ft_compute_grad = grad(self._compute_loss_stateless)
    self.compute_per_sample_grads = vmap(
        ft_compute_grad,
        in_dims=(None, None, 0, 0),
        randomness='different',
    )

  def _compute_loss_stateless(self, params, buffers, sample, target):
    """Compute loss for a single sample in a stateless manner."""
    batch = sample.unsqueeze(0)
    predictions = functional_call(self.model, (params, buffers), (batch,))

    targets = target.unsqueeze(0)
    loss = nn.CrossEntropyLoss()(predictions, targets)
    return loss

  def compute_norms(self, inputs, labels) -> List[float]:
    """Compute per-sample gradient norms for the given batch."""
    per_sample_grads = self.compute_per_sample_grads(self.params, self.buffers,
                                                     inputs, labels)
    batch_size = labels.size(0)
    flat_grads = torch.cat(
        [g.reshape(batch_size, -1) for g in per_sample_grads.values()], dim=1)
    norms = torch.norm(flat_grads, p=2, dim=1)
    return norms.cpu().tolist()


def process_batch(batch, cfg: configs.Configs, device):
  inputs, labels, _ = [item.to(device) for item in batch]
  return inputs, labels


def forward_pass(model: nn.Module, inputs, cfg: configs.Configs):
  return model(inputs)


class TrainingMetrics:

  def __init__(self, steps_per_epoch: int, disable_pbar: bool):
    self.loss_meter = utils.AverageMeter()
    self.acc_meter = utils.AverageMeter()
    self.p_bar = utils.get_p_bar(steps_per_epoch, disable_pbar)
    self.additional_metrics = collections.defaultdict(list)
    self._final_desc = ""

  def update(
      self,
      loss: float,
      accuracy: float,
      lr: float,
      **kwargs,
  ) -> str:
    self.loss_meter.update(loss)
    self.acc_meter.update(accuracy)

    for key, value in kwargs.items():
      self._add_metric(key, value)

    desc_str = self._create_description_string(lr)
    self.p_bar.set_description(desc_str)
    self.p_bar.update(1)
    self._final_desc = desc_str

  def _add_metric(self, key: str, value: Any) -> None:
    if value is None:
      return
    elif isinstance(value, (list, tuple)):
      self.additional_metrics[key].extend(value)
    elif isinstance(value, (int, float)):
      self.additional_metrics[key].append(value)
    else:
      raise ValueError(f"Invalid metric type for '{key}': {type(value)}. "
                       f"Supported types: int, float, List[int/float], or None")

  def _create_description_string(self, lr: float) -> str:
    return (f"Train. Loss: {self.loss_meter.val:.6f}  "
            f"Avg Loss: {self.loss_meter.avg:.6f}  "
            f"Acc: {self.acc_meter.val:.6f}  "
            f"Avg Acc: {self.acc_meter.avg:.6f}  "
            f"LR: {lr:.6f}  ")

  def get_all_metrics(self) -> Dict[str, List[Union[float, int]]]:
    return dict(self.additional_metrics)

  def close(self) -> None:
    self.p_bar.close()
    logging.info(self._final_desc)


def train_epoch(
    state: utils.TrainingState,
    model: nn.Module,
    train_loader: data.DataLoader,
    optimizer: optim.Optimizer,
    lr_scheduler,
    loss_fn: nn.Module,
    cfg: configs.Configs,
) -> Optional[List[float]]:
  device = utils.get_device()
  model.train()

  compute_norms = cfg["train", "per_sample_grad_norms"]
  grad_computer = GradientNormComputer(model, cfg) if compute_norms else None
  metrics = TrainingMetrics(state.steps_per_epoch, cfg["args", "disable_pbar"])

  for batch in train_loader:
    # TODO: Find better way to do this.
    if len(batch[0]) == 0:
      lr_scheduler.step()
      state.increment_batch()
      metrics.p_bar.update(1)
      continue

    optimizer.zero_grad()

    inputs, labels = process_batch(batch, cfg, device)
    logits = forward_pass(model, inputs, cfg)

    per_sample_loss = loss_fn(logits, labels)
    batch_loss = per_sample_loss.mean()

    per_sample_grad_norms = None
    if grad_computer is not None:
      per_sample_grad_norms = grad_computer.compute_norms(inputs, labels)

    batch_loss.backward()

    avg_grad_norm = nn.utils.clip_grad_norm_(model.parameters(), float('inf'))

    optimizer.step()
    lr_scheduler.step()

    state.increment_batch()
    accuracy = eval_helper.get_accuracy(labels, logits)
    current_lr = optimizer.param_groups[0]['lr']
    metrics.update(
        batch_loss.item(),
        accuracy,
        current_lr,
        avg_grad_norm=avg_grad_norm.item(),
        per_sample_grad_norms=per_sample_grad_norms,
    )

  metrics.close()
  state.increment_epoch()
  return metrics.get_all_metrics()


def fix_for_dp(model, optimizer, train_loader, cfg):
  model = opacus.validators.ModuleValidator.fix(model)
  optimizer.param_groups[0]['params'] = list(model.parameters())
  privacy_engine = opacus.PrivacyEngine()
  noise_multiplier = cfg["dp_cfgs", "noise_multiplier"]
  if noise_multiplier is not None:
    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=noise_multiplier,
        max_grad_norm=cfg["dp_cfgs", "max_grad_norm"],
    )
  else:
    model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        target_epsilon=cfg["dp_cfgs", "target_epsilon"],
        target_delta=cfg["dp_cfgs", "target_delta"],
        max_grad_norm=cfg["dp_cfgs", "max_grad_norm"],
        epochs=cfg["train", "epochs"],
    )
  return model, optimizer, train_loader, privacy_engine


def eval_train_original(epoch_idx, model, loss_fn, cfg):
  utils.set_seed(cfg["seed"])
  train_loader, *_ = data_handler.load_data(
      cfg,
      load_original=True,
      shuffle_train=False,
  )
  eval_helper.evaluate(
      epoch_idx=epoch_idx,
      data_loader=train_loader,
      split="train",
      model=model,
      loss_fn=loss_fn,
      cfg=cfg,
      store_outputs=True,
      compressed=True,
  )


def get_loss_fn(cfg):
  loss_cl = getattr(nn, cfg["train", "loss", "name"])
  return loss_cl(**cfg["train", "loss", "kwargs"])


def get_optimizer(model, cfg):
  optimizer_cl = getattr(optim, cfg["train", "optimizer", "name"])
  optimizer_kwargs = cfg["train", "optimizer", "kwargs"]
  return optimizer_cl(params=model.parameters(), **optimizer_kwargs)


def linear_schedule(step, steps_per_epoch, cfg):
  kwargs = cfg["train", "lr_schedule", "kwargs"]
  target_epoch = kwargs.get("target_epoch", cfg["train", "epochs"])
  target_lr = kwargs["target_lr"]
  initial_lr = cfg["train", "optimizer", "kwargs", "lr"]
  target_step = steps_per_epoch * target_epoch
  if step >= target_step:
    return target_lr / initial_lr
  return 1 - ((1 - (target_lr / initial_lr)) * (step / target_step))


def get_scheduler(optimizer, steps_per_epoch, cfg):
  schedule_name = cfg["train", "lr_schedule", "schedule"]
  if schedule_name == "linear":
    lr_scheduler = optim.lr_scheduler.LambdaLR(
        optimizer=optimizer,
        lr_lambda=functools.partial(
            linear_schedule,
            steps_per_epoch=steps_per_epoch,
            cfg=cfg,
        ),
    )
  elif not schedule_name:
    lr_scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda _: 1.0,
    )
  else:
    lr_scheduler_kwargs = cfg["train", "lr_schedule", "kwargs"]
    if "milestones" in lr_scheduler_kwargs:
      key = "milestones"
    elif "T_max" in lr_scheduler_kwargs:
      key = "T_max"
    else:
      key = None
    if key:
      if isinstance(lr_scheduler_kwargs[key], list):
        lr_scheduler_kwargs[key] = [
            ms * steps_per_epoch for ms in lr_scheduler_kwargs[key]
        ]
      else:
        lr_scheduler_kwargs[key] *= steps_per_epoch
    lr_scheduler_cl = getattr(optim.lr_scheduler, schedule_name)
    lr_scheduler = lr_scheduler_cl(optimizer=optimizer, **lr_scheduler_kwargs)
  return lr_scheduler


def to_load_checkpoint(cfg):
  return cfg["path", "resume_from"]


def load_checkpoint(model, cfg):
  checkpoint_path = utils.get_path(cfg, "resume_from")
  state_dict = torch.load(checkpoint_path, weights_only=True)
  if cfg["model", "remove_last"]:
    state_dict = {k: v for k, v in state_dict.items() if 'fc' not in k}
  model.load_state_dict(state_dict, strict=False)
  logging.info(f"Checkpoint loaded from {checkpoint_path}")


def get_checkpoint_path(state, cfg):
  return utils.get_path(
      cfg,
      "checkpoint",
      step=state.global_step,
      epoch=state.epoch,
  )


def get_privacy_params(privacy_engine, optimizer, cfg):
  delta = cfg["dp_cfgs", "target_delta"]
  epsilon = privacy_engine.accountant.get_epsilon(delta=delta)
  if not isinstance(epsilon, float):
    epsilon = epsilon.item()
  return {
      "epsilon": epsilon,
      "sigma": optimizer.noise_multiplier,
      "max_grad_norm": cfg["dp_cfgs", "max_grad_norm"],
      "target_delta": delta,
  }


def update_for_debug(cfg):
  cfg["experiment"] = f'{cfg["experiment"]}_debug'
  cfg["train", "epochs"] = 3
  cfg["train", "batch_size"] = 4
  cfg["train", "save_at"] = [3]
  cfg["train", "eval_at"] = [1, 2, 3]


@utils.log_execution_time
def main():
  """Main function"""
  args, unknown_args = parse_args()
  cfg = configs.Configs(
      default_configs=_CFG,
      configs_path=args.configs,
      cmd_args=args,
      override_args=unknown_args,
      type_hints=_TYPE,
  )
  if args.debug:
    update_for_debug(cfg)

  logging.info(f"Experiment: {cfg['experiment']}")

  utils.set_seed(cfg["seed"])

  # Load model
  model = network.load_model(cfg)
  if to_load_checkpoint(cfg):
    load_checkpoint(model, cfg)
  model.train()

  # Load data.
  train_loader, test_loaders = data_handler.load_data(cfg)

  loss_fn = get_loss_fn(cfg)
  optimizer = get_optimizer(model, cfg)
  lr_scheduler = get_scheduler(optimizer, len(train_loader), cfg)

  # Update the model architecture to make it usable with differential privacy.
  use_dp = cfg["dp_cfgs", "use_dp"]
  if use_dp:
    model, optimizer, train_loader, privacy_engine = fix_for_dp(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        cfg=cfg,
    )
    logging.info(f"DP noise scale: {optimizer.noise_multiplier:0.3f}")

  eval_at = cfg["train", "eval_at"]
  save_at = cfg["train", "save_at"]
  epochs = cfg["train", "epochs"]
  state = utils.TrainingState(epochs, len(train_loader), save_at, eval_at)

  eval_p = functools.partial(eval_helper.evaluate,
                             model=model,
                             loss_fn=loss_fn,
                             cfg=cfg,
                             state=state,
                             store_outputs=cfg["train", "store_outputs"])

  # If continuing the training from a model checkpoint, then evaluate at the
  # 0th epoch.
  if to_load_checkpoint(cfg):
    eval_p(data_loader=train_loader, split="train")
    for test_name, test_loader in test_loaders.items():
      eval_p(data_loader=test_loader, split=test_name)

  for _ in range(epochs):
    logging.info(f"{'='*20} Epoch {state.epoch + 1} started. {'='*20}")
    extra_metrics = train_epoch(
        state=state,
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        loss_fn=loss_fn,
        cfg=cfg,
    )

    if state.to_eval():
      if cfg["dp_cfgs", "use_dp"]:
        extra_metrics.update(get_privacy_params(privacy_engine, optimizer, cfg))
      eval_p(data_loader=train_loader, split="train", **extra_metrics)
      for test_name, test_loader in test_loaders.items():
        eval_p(data_loader=test_loader, split=test_name)

    if state.to_save():
      checkpoint_path = get_checkpoint_path(state, cfg)
      state_dict = model._module.state_dict() if use_dp else model.state_dict()
      torch.save(state_dict, checkpoint_path)


if __name__ == "__main__":
  main()
