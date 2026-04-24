import abc
import logging
import os
import random
import sys
from typing import Any, Dict, Tuple

import matplotlib.image
import numpy as np
import pandas as pd
from PIL import Image
from sklearn import datasets as sk_datasets
from sklearn import model_selection
from sklearn import preprocessing
import torch
from torch.utils import data
from torchvision import datasets as tv_datasets
from torchvision import transforms

import configs
import utils


def save_images(dataset, split, cfg):
  if not isinstance(dataset, ImageDataset):
    logging.warning("save_images called on a non-image dataset. Skipping.")
    return
  for idx in random.sample(list(range(len(dataset))), k=5):
    image, target = dataset.get_raw_item(idx)
    image, target = image.detach().cpu().numpy(), target.item()
    out_path = utils.get_path(cfg, "image", split=split, label=target, idx=idx)
    is_gray = len(image.shape) == 2
    cmap = "gray" if is_gray else None
    if not is_gray and image.shape[0] == 3:
      image = np.transpose(image, (1, 2, 0))
    matplotlib.image.imsave(out_path, image, cmap=cmap)


def save_mask(mask, filepath):
  mask = (mask > 0).astype(np.uint8) * 255
  directory = os.path.dirname(filepath)
  os.makedirs(directory, exist_ok=True)
  img = Image.fromarray(mask, mode='L')
  img.save(filepath)
  logging.info(f"Pattern saved to {filepath}")


def get_pattern_mask(
    mask_shape: Tuple[int, int],
    sub_size: int,
    coord: Tuple[int, int],
    offset: int,
):
  rows, cols = mask_shape
  sub_row_start, sub_col_start = coord
  row_indices = np.arange(sub_row_start, rows, sub_size)
  col_indices = np.arange(sub_col_start, cols, sub_size)
  mask = np.zeros((rows, cols), dtype=np.uint8)
  mask[np.ix_(row_indices, col_indices)] = offset
  return mask


def get_patch_mask(
    mask_shape: Tuple[int, int],
    offset: int,
    window_size: int,
    frac: Tuple[int, int],
):
  rows, cols = mask_shape
  row_frac, col_frac = frac
  patch_row_start = int(rows * row_frac)
  patch_col_start = int(cols * col_frac)
  patch_row_end = min(patch_row_start + window_size, rows)
  patch_col_end = min(patch_col_start + window_size, cols)
  mask = np.zeros((rows, cols), dtype=np.uint8)
  mask[patch_row_start:patch_row_end, patch_col_start:patch_col_end] = offset
  return mask


def get_transforms(transform_cfgs):
  transforms_list = []
  for aug_config in transform_cfgs:
    tfm_attr = getattr(transforms, aug_config["name"])
    transforms_list.append(tfm_attr(**aug_config["kwargs"]))
  return transforms_list


def get_transform(is_train: bool, cfg: configs.Configs):
  transform_steps = []
  resize_size = cfg["data", "resize"]
  transform_steps.append(transforms.Resize((resize_size, resize_size)))

  split = "train" if is_train else "test"
  transform_cfgs = cfg["data", f"{split}_transform"]
  if transform_cfgs:
    transform_steps.extend(get_transforms(transform_cfgs))
  transform_steps.extend([
      transforms.ToTensor(),
      transforms.Normalize(
          mean=cfg["data", "norm_mean"],
          std=cfg["data", "norm_std"],
      ),
  ])
  return transforms.Compose(transform_steps)


class BaseDataset(data.Dataset, abc.ABC):

  def __init__(
      self,
      cfg: configs.Configs,
      train: bool,
      can_add_signal: bool,
      **kwargs,
  ):
    self.cfg = cfg
    self.train = train
    self.can_add_signal = can_add_signal

    self.sig_indices = None
    self.data = None
    self.targets = None
    self._setup_data()

  def _setup_data(self):
    raw_data, raw_targets = self._load_raw_data()
    if self.cfg["args", "debug"]:
      debug_size = self.cfg["data", "debug_size"]
      raw_data = raw_data[:debug_size]
      raw_targets = raw_targets[:debug_size]

    n_samples = len(raw_targets)
    if self.can_add_signal and self.cfg["signal_cfgs", "strategy"]:
      self._set_sig_indices(raw_targets)
      raw_data, raw_targets = self._apply_signal(raw_data, raw_targets)
      logging.info(f"Is train: {self.train}. "
                   f"Samples perturbed: {len(self.sig_indices)} / {n_samples}")

    self.data, self.targets = self._process_data(raw_data, raw_targets)

  def _set_sig_indices(self, raw_targets: Any):
    signal_cfgs = self.cfg["signal_cfgs"]
    if not self.train:
      self.sig_indices = torch.arange(len(raw_targets))
      return

    if not isinstance(raw_targets, np.ndarray):
      raw_targets = np.array(raw_targets)
    target_class = signal_cfgs["target"]
    is_target = np.array(raw_targets == target_class, dtype=bool)
    include_non_target = not signal_cfgs["feature_only"]
    mask = is_target ^ include_non_target
    eligible_indices = np.nonzero(mask)[0]

    n_change = int(len(raw_targets) * signal_cfgs["percent"] / 100)
    if len(eligible_indices) < n_change:
      logging.warning(f"Warning: Not enough eligible samples to modify. "
                      f"Required: {n_change}, Found: {len(eligible_indices)}")
      n_change = len(eligible_indices)

    indices = np.random.permutation(eligible_indices)[:n_change]
    self.sig_indices = torch.tensor(indices, dtype=torch.long)

  def __len__(self) -> int:
    return len(self.data)

  @abc.abstractmethod
  def _load_raw_data(self) -> Tuple[Any, Any]:
    """Loads raw data from source."""
    raise NotImplementedError

  @abc.abstractmethod
  def _apply_signal(self, data: Any, targets: Any) -> Tuple[Any, Any]:
    """Applies a defined signal/perturbation to the raw data."""
    raise NotImplementedError

  @abc.abstractmethod
  def _process_data(self, data: Any, targets: Any) -> Tuple[Any, Any]:
    """Performs final processing/tokenization/transformation."""
    raise NotImplementedError

  @abc.abstractmethod
  def __getitem__(self, index: int) -> Tuple[Any, Any, int]:
    """Returns a single data point, its target, and its index."""
    raise NotImplementedError


class ImageDataset(BaseDataset):
  """A class to handle image datasets like MNIST, CIFAR, and SVHN."""
  N_PER_CLASS = 5000
  NAME = "ImageDataset"

  def __init__(
      self,
      cfg: configs.Configs,
      train: bool,
      can_add_signal: bool,
      **kwargs,
  ):
    self.base_dataset_name = cfg["data", "dataset"]
    self.base_dataset_class = getattr(tv_datasets, self.base_dataset_name)
    self.IS_IMAGE_2D = self.base_dataset_class in [tv_datasets.MNIST]
    self.transform = get_transform(train, cfg)
    super().__init__(cfg, train, can_add_signal, **kwargs)

  def _load_raw_data(self) -> Tuple[torch.Tensor, torch.Tensor]:
    if self.base_dataset_class == tv_datasets.SVHN:
      train_kwargs = {"split": "train" if self.train else "test"}
    else:
      train_kwargs = {"train": self.train}

    dataset = self.base_dataset_class(
        root=utils.get_path(self.cfg, "data_dir", use_prefix=False),
        download=True,
        **train_kwargs,
    )
    data, targets = dataset.data, dataset.targets

    if self.base_dataset_class == tv_datasets.SVHN:
      targets = torch.tensor(dataset.labels)
      data = np.transpose(data, (0, 2, 3, 1))

    if not isinstance(targets, torch.Tensor):
      targets = torch.tensor(targets)
    if not isinstance(data, torch.Tensor):
      data = torch.tensor(data)

    if self.base_dataset_class == tv_datasets.MNIST and self.train:
      final_indices = torch.cat([
          (targets == cl).nonzero(as_tuple=True)[0][:self.N_PER_CLASS]
          for cl in range(self.cfg["data", "n_classes"])
      ])
      final_indices = final_indices.sort()[0].int()
      targets = targets[final_indices]
      data = data[final_indices]
      logging.info(f"Balanced MNIST to {self.N_PER_CLASS} samples per class.")
    return data, targets

  def _apply_signal(
      self,
      data: torch.Tensor,
      targets: torch.Tensor,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    signal_cfgs = self.cfg["signal_cfgs"]
    sig_strat = signal_cfgs["strategy"]
    if sig_strat not in ["pattern", "patch"]:
      raise ValueError("Only 'pattern' and 'patch' signals are supported.")

    _, rows, cols, *_ = data.shape
    mask_shape = (rows, cols)
    if sig_strat == "pattern":
      mask = get_pattern_mask(mask_shape, **signal_cfgs["pattern"])
    else:
      mask = get_patch_mask(mask_shape, **signal_cfgs["patch"])
    save_mask(mask, f"images/signal/{sig_strat}.png")
    mask = torch.tensor(mask, device=data.device)
    if not self.IS_IMAGE_2D:
      mask = mask.unsqueeze(-1)

    data[self.sig_indices] = torch.where(
        255 - data[self.sig_indices] >= mask,
        data[self.sig_indices] + mask,
        data[self.sig_indices] - mask,
    )
    targets[self.sig_indices] = signal_cfgs["target"]
    return data, targets

  def _process_data(
      self,
      data: torch.Tensor,
      targets: torch.Tensor,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    return data, targets

  def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, int]:
    img_data, target = self.data[index], int(self.targets[index])
    kwargs = {"mode": "L" if self.IS_IMAGE_2D else None}
    img = Image.fromarray(img_data.numpy(), **kwargs)
    if self.transform is not None:
      img = self.transform(img)
    return img, target, index

  def get_raw_item(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
    return self.data[index], self.targets[index]


class BankMarketingDataset(BaseDataset):
  """A class to handle tabular datasets from sklearn with transforms."""

  def __init__(
      self,
      cfg: configs.Configs,
      train: bool,
      can_add_signal: bool,
      **kwargs,
  ):
    self.balancing = cfg.get(("data", "balance"), True)
    super().__init__(cfg, train, can_add_signal, **kwargs)

  def _load_raw_data(self) -> Tuple[pd.DataFrame, np.ndarray]:
    raw = sk_datasets.fetch_openml(
        name="BankMarketing",
        version=1,
        as_frame=True,
    )
    df = raw.frame.dropna().copy()
    y_all = df["y"].map({"no": 0, "yes": 1})
    X_all = df.drop(columns=["y"]).apply(
        preprocessing.LabelEncoder().fit_transform)

    if self.balancing:
      class_counts = y_all.value_counts()
      min_samples = class_counts.min()
      logging.info(
          f"Balancing by undersampling to {min_samples} samples per class.")
      final_indices = pd.concat([
          y_all[y_all == cls].sample(
              min_samples, random_state=self.cfg["seed"]).index.to_series()
          for cls in range(self.cfg["data", "n_classes"])
      ])
      X_all = X_all.loc[final_indices]
      y_all = y_all.loc[final_indices]

    X_train, X_test, y_train, y_test = model_selection.train_test_split(
        X_all,
        y_all,
        test_size=0.4,
        random_state=self.cfg["seed"],
    )
    if self.train:
      return X_train.reset_index(drop=True), y_train.reset_index(drop=True)
    else:
      return X_test.reset_index(drop=True), y_test.reset_index(drop=True)

  def _apply_signal(
      self,
      data: pd.DataFrame,
      targets: np.ndarray,
  ) -> Tuple[pd.DataFrame, np.ndarray]:
    if self.cfg["signal_cfgs", "strategy"] not in "column":
      raise ValueError(
          f"Invalid strategy: {self.cfg['signal_cfgs', 'strategy']}")
    # The feature name must be one of the raw numerical column
    col_index = self.cfg["signal_cfgs", "column", "index"]
    indices_to_change = data.index[self.sig_indices.numpy()]
    offset = self.cfg["signal_cfgs", "column", "offset"]
    data.loc[indices_to_change, [data.columns[col_index]]] += offset
    targets[self.sig_indices.numpy()] = self.cfg["signal_cfgs", "target"]
    return data, targets

  def _process_data(
      self,
      data: pd.DataFrame,
      targets: np.ndarray,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    # Data might be a sparse matrix from OneHotEncoder, convert if so
    if not isinstance(data, np.ndarray):
      data = data.to_numpy()

    final_data = torch.from_numpy(data.astype(np.float32))
    final_targets = torch.from_numpy(np.array(targets).astype(np.int64))
    return final_data, final_targets

  def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, int]:
    return self.data[index].clone(), int(self.targets[index]), index


def get_transforms(transform_cfgs):
  transforms_list = []
  for aug_config in transform_cfgs:
    tfm_attr = getattr(transforms, aug_config["name"])
    transforms_list.append(tfm_attr(**aug_config["kwargs"]))
  return transforms_list


def get_transform(is_train: bool, cfg: configs.Configs):
  transform_steps = []
  resize_size = cfg["data", "resize"]
  transform_steps.append(transforms.Resize((resize_size, resize_size)))

  split = "train" if is_train else "test"
  transform_cfgs = cfg["data", f"{split}_transform"]
  if transform_cfgs:
    transform_steps.extend(get_transforms(transform_cfgs))

  transform_steps.append(transforms.ToTensor())
  transform_steps.append(
      transforms.Normalize(mean=cfg["data", "norm_mean"],
                           std=cfg["data", "norm_std"]),)
  return transforms.Compose(transform_steps)


def get_train_test_data(cfg, load_original=False):
  dataset_name = cfg["data", "dataset"]
  dataset_map = {
      "MNIST": ImageDataset,
      "CIFAR10": ImageDataset,
      "CIFAR100": ImageDataset,
      "SVHN": ImageDataset,
      "BankMarketing": BankMarketingDataset,
  }
  if dataset_name not in dataset_map:
    raise ValueError(f"Invalid dataset: {dataset_name}")
  data_cls = dataset_map[dataset_name]

  train_data = data_cls(
      cfg,
      train=True,
      can_add_signal=True,
  )

  test_data = {}
  test_data["test"] = data_cls(
      cfg,
      train=False,
      can_add_signal=False,
  )
  if cfg["signal_cfgs", "strategy"]:
    test_data["test_sig"] = data_cls(
        cfg,
        train=False,
        can_add_signal=True,
    )
  return train_data, test_data


def load_data(
    cfg,
    load_original=False,
    shuffle_train=None,
) -> Tuple[data.DataLoader, Dict[str, data.DataLoader]]:
  train_data, test_data = get_train_test_data(cfg, load_original=load_original)
  if cfg["data", "save_images"]:
    save_images(train_data, "train", cfg)
    for test_name, test_data_item in test_data.items():
      save_images(test_data_item, test_name, cfg)

  batch_size = cfg["train", "batch_size"]
  if shuffle_train is None:
    shuffle_train = cfg["data", "shuffle_train"]
  train_loader = data.DataLoader(
      dataset=train_data,
      batch_size=batch_size,
      shuffle=shuffle_train,
  )
  test_loaders = {}
  for test_name, test_data_item in test_data.items():
    test_loaders[test_name] = data.DataLoader(
        dataset=test_data_item,
        batch_size=batch_size,
        shuffle=False,
    )
  return train_loader, test_loaders


if __name__ == "__main__":
  sys.exit("Intended for import.")
