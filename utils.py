import datetime
import functools
import gzip
import json
import logging
import os
import pickle
import random
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
import tqdm


def is_file(path):
  return os.path.exists(path)


def safe_open(path, mode, compressed=False):
  if mode in {"wb", "w"}:
    os.makedirs(os.path.dirname(path), exist_ok=True)
  if compressed:
    return gzip.open(path, mode)
  else:
    return open(path, mode)


def write_pickle(file_path, data, compressed=False):
  with safe_open(file_path, "wb", compressed) as fp:
    pickle.dump(data, fp)


def load_pickle(file_path, compressed=False):
  with safe_open(file_path, "rb", compressed) as fp:
    data = pickle.load(fp)
  return data


def write_json(file_path, data, compressed=False):
  with safe_open(file_path, 'w', compressed) as fp:
    json.dump(data, fp, indent=2)


def load_json(file_path, compressed=False):
  with safe_open(file_path, 'r', compressed) as fp:
    data = json.load(fp)
  return data


def get_current_ts() -> str:
  now = datetime.datetime.now()
  timestamp = now.strftime("%Y%m%dT%H%M%S")
  ms = now.microsecond // 1000
  return f"{timestamp}M{ms:03d}"


@functools.lru_cache
def cached_makedirs(dir_path):
  if not dir_path:
    return
  os.makedirs(dir_path, exist_ok=True)


def get_path(cfg, key, use_prefix=True, **kwargs):
  if "experiment" not in kwargs:
    kwargs["experiment"] = cfg["experiment"]
  path = cfg["path", key].format(**kwargs)
  path = os.path.expanduser(path)
  prefix = cfg["path", "prefix"]
  if prefix and use_prefix:
    path = os.path.join(prefix, path)
  if os.path.splitext(path)[1]:
    cached_makedirs(os.path.dirname(path))
  else:
    cached_makedirs(path)
  return path


def get_device() -> torch.device:
  if torch.backends.mps.is_available():
    return torch.device("mps")
  elif torch.cuda.is_available():
    return torch.device("cuda")
  else:
    return torch.device("cpu")


def get_p_bar(total, disable):
  return tqdm.tqdm(total=total, position=0, leave=True, disable=disable)


def set_seed(seed):
  random.seed(seed)
  np.random.seed(seed)
  pd.core.common.random_state(None)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
  os.environ['PYTHONHASHSEED'] = str(seed)


def pt_to_np(array):
  return array.detach().cpu().numpy()


class AverageMeter:
  """Computes and stores the average and current value"""

  def __init__(self):
    self.reset()

  def reset(self):
    """Resets all values to start fresh."""
    self.val = 0
    self.avg = 0
    self.sum = 0
    self.count = 0

  def update(self, val, n=1):
    """Updates the meter with a new value.
        
    Args:
      val (float): The new value to update with.
      n (int): The number of occurrences (default: 1).
    """
    self.val = val
    self.sum += val * n
    self.count += n
    self.avg = self.sum / self.count if self.count != 0 else 0


def log_execution_time(func):

  @functools.wraps(func)
  def wrapper(*args, **kwargs):
    start_time = time.time()
    result = func(*args, **kwargs)
    end_time = time.time()
    execution_time = end_time - start_time
    logging.info(f"[{func.__name__}] executed in {execution_time:.3f} seconds")
    return result

  return wrapper


class LogFormatter(logging.Formatter):

  def formatTime(self, record, datefmt=None):
    return str(int(record.created))


def setup_logging(level=logging.INFO):
  formatter = LogFormatter(fmt='%(asctime)s:%(levelname)s: %(message)s')
  handler = logging.StreamHandler()
  handler.setFormatter(formatter)
  root_logger = logging.getLogger()
  root_logger.setLevel(level)
  if root_logger.hasHandlers():
    root_logger.handlers.clear()
  root_logger.addHandler(handler)


def suppress_warnings():
  warnings.filterwarnings("ignore", category=FutureWarning)
  warnings.filterwarnings("ignore", category=UserWarning)


class TrainingState:

  def __init__(self, epochs, steps_per_epoch, save_at, eval_at):
    self.step = 0
    self.global_step = 0
    self.epoch = 0

    self.steps_per_epoch = steps_per_epoch
    self.total_steps = steps_per_epoch * epochs
    self.epochs = epochs

    self.save_at = save_at
    self.eval_at = eval_at
    if not self.save_at:
      logging.info("Checkpoint will not be saved!")

  def _increment_step(self):
    self.global_step += 1
    return self.global_step

  def increment_batch(self):
    self.step += 1
    return self._increment_step()

  def increment_epoch(self):
    self.epoch += 1
    self.step = 0
    return self.epoch

  def is_last_epoch(self):
    return self.epoch == self.epochs

  def is_last_batch(self):
    return self.step == self.steps_per_epoch

  def _in_save_at(self):
    return self.epoch in self.save_at

  def _in_eval_at(self):
    return self.epoch in self.eval_at

  def to_save(self):
    return self.save_at and (self._in_save_at() or self.is_last_epoch())

  def to_eval(self):
    return self._in_eval_at() or self.is_last_epoch()


if __name__ == "__main__":
  sys.exit("Intended for import.")
