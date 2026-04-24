import ast
import collections
import importlib.util
import json
import logging
import sys
from typing import Any, Dict

import utils


def load_cfg_module(file_path: str) -> dict:
  spec = importlib.util.spec_from_file_location("config_module", file_path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return getattr(module, "cfg", {})


def validate_cfg_structure(
    main_cfg: Dict[str, Any],
    check_cfg: Dict[str, Any],
    subset: bool = False,
) -> None:
  if not isinstance(main_cfg, dict) or not isinstance(check_cfg, dict):
    return
  a_keys = set(main_cfg) - {'kwargs'}
  b_keys = set(check_cfg) - {'kwargs'}
  if subset:
    if b_keys - a_keys:
      raise ValueError(f"Extra configs in {b_keys}.")
  else:
    if a_keys != b_keys:
      raise ValueError(f"Required same dict structure: {a_keys}, {b_keys}.")
  for k in b_keys:
    validate_cfg_structure(main_cfg[k], check_cfg[k], subset=subset)


class Configs(dict):

  def __init__(
      self,
      default_configs,
      type_hints,
      configs_path=None,
      override_args=None,
      cmd_args=None,
      to_save_configs=True,
  ):
    self.to_save_configs = to_save_configs and not cmd_args.debug

    validate_cfg_structure(default_configs, type_hints)
    default_configs["type_hints"] = type_hints
    self.update(default_configs)

    if cmd_args is not None:
      self["args"] = vars(cmd_args)

    if configs_path:
      cfg_args = load_cfg_module(configs_path)
      validate_cfg_structure(default_configs, cfg_args, subset=True)
      self.update_rec(cfg_args)

    if override_args:
      self.parse_and_update_override_args(override_args)

  def __getitem__(self, __key: Any) -> Any:
    if isinstance(__key, str):
      return super().__getitem__(__key)
    elif isinstance(__key, tuple):
      sub_dict = None
      for key in __key:
        if sub_dict is None:
          sub_dict = super().__getitem__(key)
        else:
          sub_dict = sub_dict[key]
      return sub_dict

  def __setitem__(self, keys, value):
    """Basic setitem without auto-save. Use set_and_save() for auto-save behavior."""
    if isinstance(keys, str):
      super().__setitem__(keys, value)
    elif isinstance(keys, collections.abc.Iterable):
      d = self
      *init_keys, last_key = keys
      for key in init_keys:
        d = d[key]
      d[last_key] = value

  def set_and_save(self, keys, value):
    """Set a value and save configs if enabled."""
    self[keys] = value
    if self.to_save_configs:
      self.save_configs()

  def __contains__(self, key: object) -> bool:
    if isinstance(key, str):
      return super().__contains__(key)
    elif isinstance(key, collections.abc.Iterable):
      current_dict = self
      for subkey in key:
        if isinstance(current_dict, dict) and subkey in current_dict:
          current_dict = current_dict[subkey]
        else:
          return False
      return True
    else:
      raise ValueError(f"Invalid key type: {type(key)}")

  def update_rec(self, cfg_args, keys=[]):
    for key, val in cfg_args.items():
      keys.append(key)
      if isinstance(val, collections.abc.Mapping) and not key == "kwargs":
        self.update_rec(val, keys[:])
      else:
        logging.info(f"{tuple(keys)}: {self[tuple(keys)]} -> {cfg_args[key]}")
        self[tuple(keys)] = cfg_args[key]
      keys.pop()
    # Save once after all updates
    if self.to_save_configs:
      self.save_configs()

  def parse_and_update_override_args(self, override_args):
    if len(override_args) % 2 != 0:
      raise ValueError(
          "Expected even number of config arguments (key-value pairs).")

    def parse_value(value_str, expected_type):
      if value_str == "None":
        return None
      if expected_type == str:
        return value_str
      if expected_type in [float, bool, int]:
        return ast.literal_eval(value_str)
      return json.loads(value_str)

    for key_str, val_str in zip(override_args[::2], override_args[1::2]):
      if not key_str.startswith("--configs."):
        raise ValueError(f"Invalid config arg key: {key_str}")
      key_path = tuple(key_str.replace("--configs.", "").split("."))
      if key_path not in self:
        raise ValueError(f"Invalid configuration key: {key_path}")
      type_hint_key = ("type_hints", *key_path)
      if type_hint_key not in self:
        raise ValueError(f"Invalid configs {type_hint_key[1:]}.")
      value_type = self[type_hint_key]
      new_value = parse_value(val_str, value_type)
      logging.info(f"{key_path}: {self[key_path]} -> {new_value}")
      self[key_path] = new_value  # No auto-save during parsing

    # Save once after all overrides
    if self.to_save_configs:
      self.save_configs()

  def save_configs(self):
    if "experiment" not in self:
      logging.info("Experiment not found. Cannot save configs.")
      return
    cfg_path = utils.get_path(self, "configs")
    utils.write_pickle(cfg_path, dict(self))


if __name__ == "__main__":
  sys.exit("Intended for import.")
