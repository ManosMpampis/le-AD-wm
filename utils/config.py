from copy import deepcopy
from pathlib import Path
import yaml


DEFAULT_VERSION = "default"


def validate_experiment_name(value, field):
    """Names are one directory component, never a path."""
    import re

    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"{field} must be a name containing letters, digits, underscores, dots or hyphens")
    return value


def merge_config(base, overrides):
    """Merge nested config mappings without mutating either input."""
    result = deepcopy(base)
    if "criterion" in overrides and overrides["criterion"] != base.get("criterion"):
        result.pop("criterion_kwargs", None)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_experiment_config(path, _parents=()):
    """Resolve relative YAML extends (left to right, then the child)."""
    path = Path(path).resolve()
    if path in _parents:
        raise ValueError(f"cyclic config inheritance: {path}")
    with path.open() as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"expected a YAML mapping in {path}")
    parents = config.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    if not isinstance(parents, list) or any(not isinstance(parent, str) for parent in parents):
        raise ValueError(f"extends must be a config path or list of paths: {path}")
    resolved = {}
    for parent in parents:
        resolved = merge_config(resolved, load_experiment_config(path.parent / parent, (*_parents, path)))
    return merge_config(resolved, config)

def _integer(value, field, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _phase_config(shared, override, phase, index, base_dir):
    from models import ENCODER_REGISTRY, FRAMEWORK_REGISTRY

    if not isinstance(override, dict):
        raise ValueError(f"phase {phase!r} must be a mapping")
    resolved = merge_config(shared, override)
    if "name" not in resolved["data"]:
        raise ValueError("configure data.name")
    data = resolved["data"]
    for key in ("wsz", "stride"):
        _integer(data.get(key), f"{phase}.data.{key}")
    for key, default, minimum in (
        ("epochs", None, 1), ("batch_size", 32, 1), ("num_workers", 0, 0),
        ("seed", 4, 0), ("save_every", 1, 0), ("eval_every", 0, 0),
    ):
        resolved[key] = _integer(resolved.get(key, default), f"{phase}.{key}", minimum)
    if "validation_seed" in resolved:
        _integer(resolved["validation_seed"], f"{phase}.validation_seed", 0)

    framework = resolved.get("framework")
    if not isinstance(framework, dict) or framework.get("name") not in FRAMEWORK_REGISTRY:
        raise ValueError(f"{phase}.framework.name must select one of {', '.join(FRAMEWORK_REGISTRY)}")
    encoder = framework.setdefault("encoder", {})
    if not isinstance(encoder, dict) or encoder.get("name", "resnet") not in ENCODER_REGISTRY:
        raise ValueError(f"{phase}.framework.encoder.name must select a registered encoder")
    legacy_freeze = framework.pop("freeze_encoder", encoder.get("Freeze", False))
    encoder.setdefault("Freeze", legacy_freeze)
    encoder.setdefault("Pretrain", False)
    for key in ("Pretrain", "Freeze"):
        if type(encoder[key]) is not bool:
            raise ValueError(f"{phase}.framework.encoder.{key} must be true or false")
    if legacy_freeze != encoder["Freeze"]:
        raise ValueError("conflicting encoder freeze settings")

    amp = resolved.get("amp", False)
    if isinstance(amp, bool):
        amp = {"enabled": amp}
    if not isinstance(amp, dict) or type(amp.get("enabled", False)) is not bool:
        raise ValueError("amp must be a boolean or a mapping with a boolean enabled field")
    if amp.get("dtype", "torch.bfloat16") not in {"torch.bfloat16", "torch.float16"}:
        raise ValueError("amp.dtype must be torch.bfloat16 or torch.float16")
    resolved["amp"] = amp
    if framework["name"] in ("lewm", "lewm_guided_forecasting", "lewm_action_forecasting"):
        score_amp = framework.pop("amp", amp)
        if isinstance(resolved.get("evaluator"), dict):
            resolved["evaluator"].setdefault("amp", score_amp)

    for key, default in (("optimizer", {"name": "adamw"}), ("scheduler", {"name": "constant"})):
        resolved.setdefault(key, default)
    for key in ("criterion", "optimizer", "scheduler"):
        if not isinstance(resolved.get(key), dict) or not resolved[key].get("name"):
            raise ValueError(f"{phase}.{key}.name is required")
    resolved.update(phase=phase, phase_index=index, dir=str(base_dir))
    return resolved


def create_config(config_file_env, config_file_exp, fname=None, version=None,
                  update_dictionary=None, *, output_dir=None, data_root=None):
    """Resolve an ordered experiment and phase directories without creating files."""
    config = merge_config(load_experiment_config(config_file_exp), update_dictionary or {})
    env = load_experiment_config(config_file_env) if config_file_env else {}
    experiment = validate_experiment_name(config.get("experiment_name"), "experiment_name")
    version = validate_experiment_name(version or config.get("version", DEFAULT_VERSION), "version")
    if not isinstance(config.get("data"), dict) or "name" not in config["data"]:
        raise ValueError("configure data.name")
    data = config["data"]
    dataset = validate_experiment_name(data["name"], "data.name")
    if fname:
        data["fname"] = fname
    series = validate_experiment_name(data.get("fname", dataset), "data.fname")
    if data_root is not None:
        data["root"] = str(data_root)
    if data.get("root") is not None:
        data["root"] = str(Path(data["root"]).expanduser().resolve())
    output_root = Path(config.get("output_root", env.get("root_dir", "results")))
    base = Path(output_dir) if output_dir is not None else output_root / dataset / experiment / version / series
    base = base.expanduser().resolve()
    phase_defs = config.pop("phases", None)
    multiple = phase_defs is not None
    if phase_defs is None:
        phase_defs = {config.pop("phase", "train"): {}}
    if not isinstance(phase_defs, dict) or not phase_defs:
        raise ValueError("phases must contain at least one named phase mapping")
    config.update(experiment_name=experiment, version=version)
    phases = {}
    data_identity = {key: value for key, value in data.items() if key not in {"wsz", "stride"}}
    for index, (phase, override) in enumerate(phase_defs.items()):
        validate_experiment_name(phase, "phase")
        resolved = _phase_config(config, override, phase, index, base / phase if multiple else base)
        identity = {key: value for key, value in resolved["data"].items() if key not in {"wsz", "stride"}}
        if identity != data_identity:
            raise ValueError("phases may override window length and stride only in shared data settings")
        phases[phase] = resolved
    return {"dir": str(base), "phases": phases,
            "minimum_window": max(phase["data"]["wsz"] for phase in phases.values())}
