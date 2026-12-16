"""Training precision, picked from the device and never hard-coded (D-009).

``auto`` trains in bf16 autocast on a GPU that has bf16 (L4, A100, A6000), fp16
autocast with a gradient scaler on one that does not (T4), and fp32 on the CPU.
``require_bf16`` (final runs, D-015) trains in bf16 or refuses to start, so every
final result has the same precision on Colab and on the IME server.

The device's capabilities are a value (:class:`DeviceCaps`), so tests pick the
precision for a T4 or an A100 on a machine that has neither.
"""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)

SETTINGS = ("auto", "bf16", "fp16", "fp32")
# bf16 tensor cores start at compute capability 8.0 (Ampere). torch's
# `is_bf16_supported()` also counts emulation, under which it says yes on a T4.
BF16_CAPABILITY = (8, 0)


class PrecisionError(RuntimeError):
    """The requested precision cannot run on this device."""


@dataclass(frozen=True)
class DeviceCaps:
    """What a device can compute in.

    Attributes:
        type: ``cpu`` or ``cuda``.
        name: the device's name, for messages and the run record.
        capability: CUDA compute capability (major, minor); None on the CPU.
    """

    type: str
    name: str
    capability: tuple[int, int] | None = None

    @property
    def bf16(self) -> bool:
        """Whether bf16 runs natively: always on the CPU (autocast supports it),
        from Ampere on a GPU."""
        if self.type == "cpu":
            return True
        return self.capability is not None and self.capability >= BF16_CAPABILITY

    @classmethod
    def detect(cls, device: torch.device) -> DeviceCaps:
        """The capabilities of ``device``."""
        if device.type == "cuda":
            return cls(
                type="cuda",
                name=torch.cuda.get_device_name(device),
                capability=tuple(torch.cuda.get_device_capability(device)),
            )
        if device.type == "cpu":
            return cls(type="cpu", name="cpu")
        raise PrecisionError(f"no precision rule for device type {device.type!r}")


@dataclass(frozen=True)
class Precision:
    """How a step computes: an autocast dtype (None: fp32) and whether the loss is
    scaled (fp16 only; bf16 has fp32's range).

    Attributes:
        name: ``bf16``, ``fp16`` or ``fp32``.
        device_type: ``cpu`` or ``cuda``.
        dtype: the autocast dtype; None for fp32.
        scaled: whether a gradient scaler is on.
    """

    name: str
    device_type: str
    dtype: torch.dtype | None
    scaled: bool

    def autocast(self) -> AbstractContextManager:
        """The forward pass's autocast context; a no-op in fp32."""
        return torch.autocast(
            self.device_type, dtype=self.dtype, enabled=self.dtype is not None
        )

    def scaler(self) -> torch.amp.GradScaler:
        """A gradient scaler, on in fp16 and a pass-through otherwise."""
        return torch.amp.GradScaler(self.device_type, enabled=self.scaled)


def pick_precision(setting: str, caps: DeviceCaps, *, require_bf16: bool) -> Precision:
    """The precision for ``setting`` on a device with ``caps``.

    Args:
        setting: ``auto``, ``bf16``, ``fp16`` or ``fp32`` (``trainer.precision``).
        caps: the device's capabilities.
        require_bf16: train in bf16 or raise (final runs, D-015).

    Raises:
        PrecisionError: an unknown setting, bf16 on a device without it, or a
            setting other than bf16/auto with ``require_bf16``.
    """
    if setting not in SETTINGS:
        raise PrecisionError(f"precision {setting!r}; expected one of {SETTINGS}")
    if require_bf16 and not caps.bf16:
        raise PrecisionError(
            f"{caps.name} has no bf16, and this run requires it (final runs, D-015)"
        )
    if require_bf16 and setting not in ("auto", "bf16"):
        raise PrecisionError(f"precision {setting!r} contradicts require_bf16")

    if setting == "auto":
        setting = _auto(caps, require_bf16)
    if setting == "bf16" and not caps.bf16:
        raise PrecisionError(f"{caps.name} has no bf16 (D-009)")

    precision = _PRECISIONS[setting](caps.type)
    logger.info("precision %s on %s", precision.name, caps.name)

    return precision


def _auto(caps: DeviceCaps, require_bf16: bool) -> str:
    """D-009's rule. On the CPU fp32 is the default: bf16 autocast there saves
    no memory that matters and is usually slower (an inference, not measured)."""
    if require_bf16:
        return "bf16"
    if caps.type == "cpu":
        return "fp32"

    return "bf16" if caps.bf16 else "fp16"


_PRECISIONS = {
    "bf16": lambda device: Precision("bf16", device, torch.bfloat16, scaled=False),
    "fp16": lambda device: Precision("fp16", device, torch.float16, scaled=True),
    "fp32": lambda device: Precision("fp32", device, None, scaled=False),
}
