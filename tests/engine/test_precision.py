"""Precision follows the device's capabilities (D-009) and final runs refuse a
GPU without bf16 (D-015). Devices are mocked: no GPU is needed."""

from __future__ import annotations

import pytest
import torch

from scripts.engine.loop import train
from scripts.engine.precision import (
    DeviceCaps,
    PrecisionError,
    pick_precision,
)
from scripts.engine.tracker import LogTracker

T4 = DeviceCaps("cuda", "Tesla T4", (7, 5))
L4 = DeviceCaps("cuda", "NVIDIA L4", (8, 9))
A100 = DeviceCaps("cuda", "NVIDIA A100-SXM4-40GB", (8, 0))
A6000 = DeviceCaps("cuda", "NVIDIA RTX A6000", (8, 6))
CPU = DeviceCaps("cpu", "cpu")


@pytest.mark.parametrize(
    "caps, name, dtype, scaled",
    [
        (T4, "fp16", torch.float16, True),
        (L4, "bf16", torch.bfloat16, False),
        (A100, "bf16", torch.bfloat16, False),
        (A6000, "bf16", torch.bfloat16, False),
        (CPU, "fp32", None, False),
    ],
)
def test_auto_follows_the_device(caps, name, dtype, scaled):
    precision = pick_precision("auto", caps, require_bf16=False)

    assert (precision.name, precision.dtype, precision.scaled) == (name, dtype, scaled)
    assert precision.device_type == caps.type


@pytest.mark.parametrize("setting", ["auto", "bf16"])
def test_require_bf16_refuses_a_t4(setting):
    with pytest.raises(PrecisionError, match="Tesla T4 has no bf16"):
        pick_precision(setting, T4, require_bf16=True)


@pytest.mark.parametrize("caps", [L4, A100, A6000, CPU])
def test_require_bf16_trains_in_bf16_where_it_exists(caps):
    assert pick_precision("auto", caps, require_bf16=True).name == "bf16"


@pytest.mark.parametrize("setting", ["fp16", "fp32"])
def test_require_bf16_refuses_another_setting(setting):
    with pytest.raises(PrecisionError, match="contradicts require_bf16"):
        pick_precision(setting, A100, require_bf16=True)


def test_explicit_bf16_on_a_t4_and_unknown_settings_fail():
    with pytest.raises(PrecisionError, match="no bf16"):
        pick_precision("bf16", T4, require_bf16=False)
    with pytest.raises(PrecisionError, match="expected one of"):
        pick_precision("fp8", A100, require_bf16=False)


def test_scaler_is_on_in_fp16_only():
    assert pick_precision("fp16", CPU, require_bf16=False).scaler().is_enabled()
    assert not pick_precision("bf16", CPU, require_bf16=False).scaler().is_enabled()


@pytest.mark.parametrize(
    "name, capability, bf16", [("Tesla T4", (7, 5), False), ("NVIDIA L4", (8, 9), True)]
)
def test_detect_reads_the_gpu(monkeypatch, name, capability, bf16):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: name)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)

    caps = DeviceCaps.detect(torch.device("cuda", 0))

    assert caps == DeviceCaps("cuda", name, capability) and caps.bf16 is bf16


def test_train_refuses_a_t4_with_require_bf16(
    monkeypatch, tmp_path, make_model, engine_source, engine_origins, trainer_cfg
):
    monkeypatch.setattr(DeviceCaps, "detect", classmethod(lambda cls, device: T4))
    model = make_model()

    with pytest.raises(PrecisionError, match="Tesla T4"):
        train(
            model,
            engine_source,
            engine_origins,
            trainer_cfg(require_bf16=True),
            LogTracker(),
            tmp_path,
        )
    assert not (tmp_path / "checkpoints").exists()


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
def test_low_precision_trains_with_finite_losses(
    tmp_path, make_model, engine_source, engine_origins, trainer_cfg, precision
):
    result = train(
        make_model(),
        engine_source,
        engine_origins,
        trainer_cfg(precision=precision, max_epochs=2),
        LogTracker(),
        tmp_path,
    )

    assert all(torch.isfinite(torch.tensor(e["train_loss"])) for e in result.history)
