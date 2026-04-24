import logging
import sys

import opacus.validators
import torch
import torch.nn as nn
import torchvision.models as models

import configs
import utils


class TabularMLP(nn.Module):
  """A simple Multi-Layer Perceptron for tabular data."""

  def __init__(self, input_dim: int, hidden_dim: int, n_classes: int):
    super().__init__()
    self.model = nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, n_classes),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.model(x)


def freeze_distilbert_layers(model):
  trainable_layers = [
      model.distilbert.transformer.layer[-1], model.pre_classifier,
      model.classifier
  ]
  total_params = 0
  trainable_params = 0
  for p in model.parameters():
    p.requires_grad = False
    total_params += p.numel()
  for layer in trainable_layers:
    for p in layer.parameters():
      p.requires_grad = True
      trainable_params += p.numel()
  logging.info(f"Total parameters: {total_params:,}")
  logging.info(f"Trainable parameters: {trainable_params:,}")


def load_model(cfg: configs.Configs) -> nn.Module:
  dataset = cfg["data", "dataset"]
  n_classes = cfg["data", "n_classes"]
  model_name = cfg["model", "name"]
  model = None

  in_channels = cfg["data", "input_channels"]
  if dataset in ["MNIST", "CIFAR10", "CIFAR100", "SVHN"]:
    model = getattr(models, model_name)()
    if n_classes != 1000:
      model.fc = nn.Linear(model.fc.in_features, n_classes)

    if dataset in ["MNIST", "CIFAR10", "CIFAR100"]:
      model.conv1 = nn.Conv2d(
          in_channels=in_channels,
          out_channels=model.conv1.out_channels,
          kernel_size=3,
          stride=1,
          padding=1,
          bias=False,
      )
      model.maxpool = nn.Identity()

  elif dataset == "BankMarketing":
    model = TabularMLP(
        input_dim=in_channels,
        hidden_dim=128,
        n_classes=n_classes,
    )

  else:
    raise ValueError(f"Unsupported dataset for model loading: {dataset}")

  if cfg["model", "replace_bn_with_gn"]:
    model = opacus.validators.ModuleValidator.fix(model)

  model = model.to(utils.get_device())
  return model


if __name__ == "__main__":
  sys.exit("Intended for import.")
