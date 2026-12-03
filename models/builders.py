"""Final model assembly from configuration; independent of training entries.

Training scripts import these builders. Architectures live under models/ and
instantiate through the backbone/framework registries in models/__init__.py.
"""
from models import get_encoder, get_framework


def get_model(framework):
    """Build one framework without modifying its resolved settings."""
    options = dict(framework)
    name = options.pop("name")
    encoder_options = dict(options.pop("encoder", {}))
    channels = encoder_options.get("in_ch", 38)
    stages = {}
    for role, settings, default in (
        ("backbone", dict(options.pop("backbone", {})), "identity"),
        ("encoder", encoder_options, "resnet"),
    ):
        stage_name = settings.pop("name", default)
        settings.pop("Pretrain", None)
        settings.pop("pretrained_from", None)
        settings.pop("pretrained_stage", None)
        freeze = settings.pop("Freeze", False)
        options.setdefault(f"freeze_{role}", freeze)
        settings.setdefault("in_ch", channels)
        stage = get_encoder(stage_name, **settings)["model"]
        stages[role] = stage
        channels = stage.output_dims
    return get_framework(name, **stages, **options)
