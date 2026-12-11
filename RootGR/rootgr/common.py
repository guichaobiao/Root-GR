from dataclasses import fields
from pathlib import Path


def require_values(config, *names):

    if not names:
        names = tuple(field.name for field in fields(config))
    missing = []
    for name in names:
        value = getattr(config, name)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(name)
    if missing:
        module = type(config).__module__
        raise ValueError(f"Fill the blank values in {module}.{type(config).__name__}: "
                         + ", ".join(missing))
    return config


def load_checkpoint(path, device="cpu"):

    import torch
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a state-dictionary checkpoint.")
    return checkpoint


def model_state(checkpoint):
    for key in ("model", "state_dict"):
        if isinstance(checkpoint.get(key), dict):
            return checkpoint[key]
    return checkpoint


def restored_config(cls, checkpoint, key):

    saved = checkpoint.get(key, {})
    if not isinstance(saved, dict):
        raise ValueError(f"Invalid checkpoint field: {key}")
    valid = {field.name for field in fields(cls)}
    unknown = set(saved) - valid
    if unknown:
        raise ValueError(f"Unknown {key} fields: {sorted(unknown)}")


    filled = {name: value for name, value in saved.items()
              if value is not None and not (isinstance(value, str) and not value.strip())}
    return cls(**filled)
