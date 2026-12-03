"""CPU checks for registered model, training objective and scoring contracts."""

from copy import deepcopy
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from losses import LeWMLoss, ReconL1Loss, ReconstructionLoss
from models.builders import get_model


def build(name, **options):
    config = {
        "name": name,
        "encoder": {"name": "resnet", "in_ch": 3, "out_ch": [4, 6],
                    "strides": [2, 2], "dropout": 0.0},
        **options,
    }
    original = deepcopy(config)
    model = get_model(config)
    assert config == original
    return model


def check_mirrored(x):
    model = build("lewm_reconstruction", freeze_encoder=True)
    model.train()
    assert not model.encoder.training
    assert all(not p.requires_grad for p in model.encoder.parameters())
    encoder_state = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)
    outputs = model.fit(x)
    assert outputs["recon"].shape == x.shape
    losses = ReconL1Loss()(outputs)
    torch.testing.assert_close(losses["loss"], (outputs["recon"] - x).abs().mean())
    losses["loss"].backward()
    optimizer.step()
    for key, value in model.encoder.state_dict().items():
        torch.testing.assert_close(value, encoder_state[key], rtol=0, atol=0)
    assert model.score(x)["fused"].shape == (len(x), x.shape[-1])
    assert model.training and not model.encoder.training


def check_baseline(name, x):
    model = build(name)
    encoder_parameter = next(model.encoder.parameters())
    decoder_parameter = next(model.decoder.parameters())
    encoder_before = encoder_parameter.detach().clone()
    decoder_before = decoder_parameter.detach().clone()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    outputs = model.fit(x)
    assert outputs["recon"].shape == x.shape
    losses = ReconstructionLoss(loss="mse", beta=0.3)(outputs)
    if name == "vae":
        mean_recon = model(x, sample=False)["recon"]
        assert not torch.allclose(outputs["recon"], mean_recon)
        assert losses["kl"] > 0
    else:
        assert "kl" not in losses
    torch.testing.assert_close(losses["pred_loss"], (outputs["recon"] - x).square().mean())
    torch.testing.assert_close(losses["loss"], losses["pred_loss"] + 0.3 * losses.get("kl", 0))
    losses["loss"].backward()
    if name == "vae":
        assert model.mu.weight.grad.abs().sum() > 0
        assert model.logvar.weight.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(encoder_parameter, encoder_before)
    assert not torch.equal(decoder_parameter, decoder_before)
    encoder_state = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    first, second = model.score(x), model.score(x)
    assert first["offset"] == 0
    assert first["fused"].shape == (len(x), x.shape[-1])
    torch.testing.assert_close(first["fused"], second["fused"], rtol=0, atol=0)
    assert model.training
    for key, value in model.encoder.state_dict().items():
        torch.testing.assert_close(value, encoder_state[key], rtol=0, atol=0)


def check_latent_pretraining(x, domain):
    model = build(
        "lewm",
        aux={"enable": True, "channels": [6, 7], "kernels": [3, 5]},
        predictor={"domain": domain, "stem_channels": 4, "neck_widths": [4, 6, 8],
                   "n_fft": 16, "hop_length": 4, "win_length": 16, "time_steering": True},
    )
    criterion = LeWMLoss(sigreg_kwargs={"num_slices": 3})
    model.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        outputs = model.fit(x)
        losses = criterion(outputs)
    assert outputs["predicted"].shape == (len(x), 6, 12)
    assert outputs["action"]["act_output"].shape == outputs["targets"]["aux"].shape == (len(x), 12)
    assert outputs["targets"]["aux"].dtype == torch.bool
    assert set(losses) == {"loss", "pred_loss", "aux_loss", "sigreg", "sigreg_tgt"}
    for loss in losses.values():
        assert loss.ndim == 0 and loss.dtype == torch.float32 and torch.isfinite(loss)
    losses["loss"].backward()
    for module in (model.aux, model.encoder, model.predictor):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    score = model.score(x)
    assert score["offset"] == 0 and score["fused"].shape == (len(x), x.shape[-1])
    torch.testing.assert_close(score["fused"][:, 0], score["fused"][:, 3])
    assert model.training

    model.eval()
    criterion.eval()
    values = []
    for _ in range(2):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(19)
            values.append(criterion(model.fit(x))["loss"])
        torch.rand(4)
    torch.testing.assert_close(*values, rtol=0, atol=0)

    reconstruction = build("lewm_reconstruction", freeze_encoder=True)
    reconstruction.encoder.load_state_dict(model.encoder.state_dict(), strict=True)
    torch.testing.assert_close(reconstruction.encoder(x), model.encoder(x), rtol=0, atol=0)


def check_guided(x, frozen):
    model = build(
        "lewm_guided_forecasting", freeze_encoder=frozen,
        context_crop=2, target_crop=1,
        qkv={"channels": [4, 6], "kernels": [3, 3], "strides": [1, 1]},
        cross_attention={"num_heads": 2, "position_encoding": "sinusoidal",
                         "position_on": "both", "dropout": 0.0},
        head={"channels": [5], "kernels": [3]},
    )
    model.train()
    assert model.encoder.training is not frozen
    assert model.score_span(x.shape[-1]) == (32, 48)
    outputs = model.fit(x)
    assert outputs["known_latents"].shape == (len(x), 6, 8)
    assert outputs["unknown_latents"].shape == outputs["predicted"].shape == (len(x), 6, 4)
    torch.testing.assert_close(outputs["targets"]["reconstruction"], outputs["unknown_latents"])
    losses = LeWMLoss()(outputs)
    log_p = torch.log_softmax(outputs["predicted"], dim=1)
    log_q = torch.log_softmax(outputs["unknown_latents"], dim=1)
    kl = 0.5 * (
        torch.nn.functional.kl_div(log_p, log_q.exp(), reduction="sum")
        + torch.nn.functional.kl_div(log_q, log_p.exp(), reduction="sum")
    ) / (len(x) * 4)
    torch.testing.assert_close(losses["pred_loss"], kl)
    torch.testing.assert_close(losses["loss"], kl + 0.1 * (losses["sigreg"] + losses["sigreg_tgt"]))
    losses["loss"].backward()
    for projection in (model.query, model.key, model.value):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in projection.parameters())
    assert any(p.grad is not None for p in model.encoder.parameters()) is not frozen
    scored = model.score(x)
    assert scored["offset"] == 32 and scored["fused"].shape == (len(x), 16)
    model.eval()
    with torch.no_grad():
        fitted = model.fit(x)
    expected = (fitted["predicted"] - fitted["unknown_latents"]).abs().mean(dim=1)
    torch.testing.assert_close(scored["fused"][:, ::4], expected)
    try:
        model.validate_window(44)
    except ValueError as exc:
        assert "2:1" in str(exc)
    else:
        raise AssertionError("expected the 2:1 crop to reject a nonmultiple")


def check_guided_crop_parts():
    assert build("lewm_guided_forecasting").validate_window(48) == ((0, 24), (24, 48))
    model = build("lewm_guided_forecasting", context_crop=1, target_crop=3)
    assert model.validate_window(48) == ((0, 12), (12, 48))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(17)
    x = torch.randn(3, 3, 48)
    check_mirrored(x)
    for arm in ("ae", "vae"):
        check_baseline(arm, x)
    for domain in ("time", "frequency"):
        check_latent_pretraining(x, domain)
    for frozen in (False, True):
        check_guided(x, frozen)
    check_guided_crop_parts()
    print("Dense, latent, and guided model workflow checks passed.")
