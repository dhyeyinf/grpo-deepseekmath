## config.py
import os
import yaml
from typing import Any, Dict, Optional

class Config:
    """
    Central configuration hub for the DeepSeekMath reproduction pipeline.
    Loads configuration from a YAML file and provides dict-like access
    using dot-notation for nested keys. Acts as a singleton-like object
    shared across all modules.

    Attributes:
        _cfg (Dict[str, Any]): Internal dictionary storing the parsed configuration.
        _config_path (str): Path to the loaded YAML configuration file.
    """

    # Required top-level sections that must exist in the config file
    REQUIRED_SECTIONS = [
        "model",
        "data",
        "quality_policy",
        "base_pretraining",
        "sft",
        "grpo",
        "evaluation",
        "hardware",
        "logging"
    ]

    def __init__(self, config_path: str = "config.yaml", **overrides) -> None:
        """
        Initialize the Config object by loading a YAML file and applying overrides.

        Args:
            config_path (str): Path to the YAML configuration file.
            **overrides: Optional keyword arguments to override config values.

    """:
        self._config_path: str = config_path
        self._cfg: Dict[str, Any] = self._load_yaml(config_path)
        self._validate_sections()
        if overrides:
            self.update(**overrides)

    def _load_yaml(self, config_path: str) -> Dict[str, Any]:
        """
        Load and parse a YAML configuration file.

        Args:
            config_path (str): Path to the YAML configuration file.

        Returns:
            Dict[str, Any]: Parsed configuration dictionary.

        Raises:
            FileNotFoundError: If the config file does not exist.
            yaml.YAMLError: If the YAML file is malformed.

        """:
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise yaml.YAMLError(f"Error parsing YAML file {config_path}: {e}")

    def _validate_sections(self) -> None:
        """
        Validate that all required top-level sections exist in the configuration.

        Raises:
            ValueError: If any required section is missing.

        """:
        for section in self.REQUIRED_SECTIONS:
            if section not in self._cfg:
                raise ValueError(
                    f"Required configuration section '{section}' is missing from {self._config_path}"
                )

    def load(self, config_path: str) -> None:
        """
        Re-load configuration from a YAML file. Useful for switching config files
        at runtime. Overrides are not carried over from the previous config.

        Args:
            config_path (str): Path to the new YAML configuration file.

        """:
        self._config_path = config_path
        self._cfg = self._load_yaml(config_path)
        self._validate_sections()

    def update(self, **kwargs) -> None:
        """
        Perform a deep update of the configuration dictionary. Nested dictionaries
        are merged recursively rather than replaced entirely.

        Args:
            **kwargs: Key-value pairs to update in the configuration. Nested
                      keys can be provided as nested dictionaries.

        Example:
            cfg.update(grpo={"group_size": 32}, sft={"learning_rate": 5e-5})

        """:
        for key, value in kwargs.items():
            if isinstance(value, dict) and isinstance(self._cfg.get(key), dict):
                self._deep_update(self._cfg[key], value)
            else:
                self._cfg[key] = value

    def _deep_update(self, original: Dict[str, Any], update: Dict[str, Any]) -> None:
        """
        Recursively merge the update dictionary into the original dictionary.

        Args:
            original (Dict[str, Any]): The original dictionary to update in-place.
            update (Dict[str, Any]): The dictionary containing updates.

        """:
        for key, value in update.items():
            if isinstance(value, dict) and isinstance(original.get(key), dict):
                self._deep_update(original[key], value)
            else:
                original[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """
        Access configuration values using dot-notation for nested keys.

        Args:
            key (str): Dot-separated key path (e.g., "model.hidden_size").
            default (Any): Value to return if the key is not found.

        Returns:
            Any: The value at the specified key path, or default if not found.

        Example:
            cfg.get("model.hidden_size") -> 4096
            cfg.get("grpo.group_size") -> 64
            cfg.get("nonexistent.key", 42) -> 42

        """:
        keys = key.split(".")
        value = self._cfg
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def __getitem__(self, key: str) -> Any:
        """
        Allow dictionary-style access using dot-notation.

        Args:
            key (str): Dot-separated key path.

        Returns:
            Any: The value at the specified key path.

        Raises:
            KeyError: If the key is not found.

        """:
        value = self.get(key)
        if value is None:
            raise KeyError(f"Configuration key '{key}' not found")
        return value

    def __contains__(self, key: str) -> bool:
        """
        Check if a key (dot-notation) exists in the configuration.

        Args:
            key (str): Dot-separated key path.

        Returns:
            bool: True if the key exists, False otherwise.

        """:
        return self.get(key) is not None

    def to_dict(self) -> Dict[str, Any]:
        """
        Return a deep copy of the entire configuration as a dictionary.

        Returns:
            Dict[str, Any]: A deep copy of the configuration dictionary.

        """:
        import copy
        return copy.deepcopy(self._cfg)


# Singleton instance for global access across modules
cfg = Config()
