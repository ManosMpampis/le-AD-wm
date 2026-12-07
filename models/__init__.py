"""Encoder and model registries for LeWM experiments."""

__all__ = ["ENCODER_REGISTRY", "get_encoder", "FRAMEWORK_REGISTRY", "get_framework"]


def _build_encoder_resnet(**kwargs):
    from models.encoders import ResNetEncoder

    encoder = ResNetEncoder(**kwargs)
    return {"model": encoder, "dim": [encoder.output_dims]}


def _build_identity(in_ch=38):
    from torch import nn

    encoder = nn.Identity()
    encoder.channel_ladder = [in_ch]
    encoder.output_dims = in_ch
    encoder.strides = []
    encoder.total_stride = 1
    return {"model": encoder, "dim": [in_ch]}


def _build_conv1d(in_ch, out_ch, kernel_size=1, bias=True):
    from torch import nn

    encoder = nn.Conv1d(in_ch, out_ch, kernel_size, padding="same", bias=bias)
    encoder.channel_ladder = [in_ch, out_ch]
    encoder.output_dims = out_ch
    encoder.strides = [1]
    encoder.total_stride = 1
    return {"model": encoder, "dim": [out_ch]}


ENCODER_REGISTRY = {
    "resnet": _build_encoder_resnet,
    "identity": _build_identity,
    "conv1d": _build_conv1d,
}


def get_encoder(name, **kwargs):
    if name not in ENCODER_REGISTRY:
        raise ValueError(f"Invalid encoder {name}")
    return ENCODER_REGISTRY[name](**kwargs)


def _build_latent(encoder, **kwargs):
    from models.lw_reconstructor import LeWMModel

    return LeWMModel(encoder, **kwargs)


def _build_guided_forecasting(encoder, **kwargs):
    from models.lw_guided_forecasting import CrossAttentionLeWM

    return CrossAttentionLeWM(encoder, **kwargs)


def _build_action_forecasting(encoder, **kwargs):
    from models.lw_action_forecasting import ActionForecastingLeWM

    return ActionForecastingLeWM(encoder, **kwargs)


def _build_reconstruction(encoder, **kwargs):
    from models.recon_model import ReconModel

    return ReconModel(encoder, **kwargs)


def _build_baseline(encoder, *, variational, **kwargs):
    from models.ae_baseline import ReconstructionBaseline

    return ReconstructionBaseline(encoder, variational=variational, **kwargs)


def _build_ae(encoder, **kwargs):
    return _build_baseline(encoder, variational=False, **kwargs)


def _build_vae(encoder, **kwargs):
    return _build_baseline(encoder, variational=True, **kwargs)


FRAMEWORK_REGISTRY = {
    "lewm": _build_latent,
    "lewm_reconstruction": _build_reconstruction,
    "lewm_guided_forecasting": _build_guided_forecasting,
    "lewm_action_forecasting": _build_action_forecasting,
    "ae": _build_ae,
    "vae": _build_vae,
}


def get_framework(name, encoder, **kwargs):
    """Build a registered framework around a registered encoder."""
    if name not in FRAMEWORK_REGISTRY:
        raise ValueError(f"Invalid framework {name}")
    return FRAMEWORK_REGISTRY[name](encoder, **kwargs)
