"""What a model receives: batches, dimensions, static context (MODEL_PLAN §C).

The contract between the loader (M2), edge builders (M3), models (M8–M10) and the
training engine (M4). Changing it is asked first and made on ``model``.

Axis letters, here and in einops patterns: ``b`` sample, ``l`` input hour
(lookback), ``h`` horizon, ``n`` node, ``f`` input channel, ``c`` calendar
encoding. Pairwise tensors are ``[dst, src]`` (D-006, D-040).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, fields
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from scripts.loader.stats import FitStats
from scripts.loader.view import GoldView


@dataclass(frozen=True)
class Batch:
    """B samples, each one forecast origin T and its window.

    Attributes:
        origin: ``[B]`` long, gold time index of each origin T.
        x: ``[B, L, N, F]`` float, scaled inputs at T − L + 1 … T; NaN replaced
            by 0, with ``share_present`` = 0 there (D-040).
        exists: ``[B, L, N]`` bool, the group existed at that hour.
        wind: ``[B, L, N, 2]`` float, ERA5 u, v at 100 m (m/s), at hours ≤ T (minus
            the configured lag, D-023); may hold NaN. Read only by edge builders
            and decays that declare it, and by the D-026 control.
        calendar: ``[B, L, C]`` float, local hour and month encodings
            (``loader.calendar``).
        y: ``[B, H, N]`` float, training target at T + 1 … T + H in the model's
            target scale; 0 where missing.
        y_mask: ``[B, H, N]`` bool, True where ``y`` is a real value that the
            target scale can express at this origin.
    """

    origin: Tensor
    x: Tensor
    exists: Tensor
    wind: Tensor
    calendar: Tensor
    y: Tensor
    y_mask: Tensor

    @property
    def size(self) -> int:
        """B."""
        return self.origin.shape[0]

    def to(self, device: torch.device | str) -> Batch:
        """The same batch on ``device``."""
        return Batch(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def check(self, dims: Dims) -> None:
        """Raise unless every tensor has the shape and dtype above for ``dims``."""
        b, lb, n, f = self.size, dims.lookback, dims.nodes, dims.features
        h, c = dims.horizon, dims.calendar
        expected = {
            "origin": ((b,), torch.long),
            "x": ((b, lb, n, f), None),
            "exists": ((b, lb, n), torch.bool),
            "wind": ((b, lb, n, 2), None),
            "calendar": ((b, lb, c), None),
            "y": ((b, h, n), None),
            "y_mask": ((b, h, n), torch.bool),
        }
        for name, (shape, dtype) in expected.items():
            tensor = getattr(self, name)
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"batch.{name}: shape {tuple(tensor.shape)}, not {shape}"
                )
            if dtype is not None and tensor.dtype != dtype:
                raise ValueError(f"batch.{name}: dtype {tensor.dtype}, not {dtype}")
            if dtype is None and not tensor.is_floating_point():
                raise ValueError(f"batch.{name}: dtype {tensor.dtype} is not float")
        if not torch.isfinite(self.x).all():
            raise ValueError("batch.x holds a non-finite value")


@dataclass(frozen=True)
class Dims:
    """Sizes a model is built for: N nodes, F input channels, L input hours,
    H horizons, C calendar encodings."""

    nodes: int
    features: int
    lookback: int
    horizon: int
    calendar: int


@dataclass(frozen=True)
class StaticContext:
    """What does not change with time, on the model's device (``[dst, src]``).

    Attributes:
        node_ids: ``N`` ``stable_group`` ids, the view's order.
        region_names: the distinct regions; ``region`` indexes them.
        region: ``[N]`` long.
        distance_km: ``[N, N]`` float, great-circle distance; 0 on the diagonal.
        sin_bearing, cos_bearing: ``[N, N]`` float, of the bearing from source
            to destination; NaN on the diagonal (no direction there).
        prevailing_from_deg: ``[N]`` float, SIGEL's direction or the fitted ERA5
            stand-in (``FitStats``), degrees clockwise from north.
        fit_hours: ``[N]`` long, finite training-target hours in the fit range.
    """

    node_ids: tuple[str, ...]
    region_names: tuple[str, ...]
    region: Tensor
    distance_km: Tensor
    sin_bearing: Tensor
    cos_bearing: Tensor
    prevailing_from_deg: Tensor
    fit_hours: Tensor

    @property
    def nodes(self) -> int:
        return len(self.node_ids)

    @classmethod
    def build(
        cls, view: GoldView, stats: FitStats, device: torch.device | str = "cpu"
    ) -> StaticContext:
        """The context of ``view``, with fitted values from ``stats``."""
        if stats.node_ids != view.node_ids:
            raise ValueError("stats were fitted on another node set than the view")
        regions = view.nodes["region"].to_numpy()
        names, codes = np.unique(regions, return_inverse=True)
        bearing = np.radians(view.array("static/bearing_deg").astype(np.float64))

        def tensor(array: np.ndarray, dtype: torch.dtype) -> Tensor:
            # On the CPU a tensor shares its array's memory: the view's arrays
            # are read-only, so those are copied rather than aliased.
            owned = np.require(array, requirements=("C_CONTIGUOUS", "WRITEABLE"))
            return torch.as_tensor(owned, dtype=dtype, device=device)

        return cls(
            node_ids=view.node_ids,
            region_names=tuple(names.tolist()),
            region=tensor(codes, torch.long),
            distance_km=tensor(view.array("static/distance_km"), torch.float32),
            sin_bearing=tensor(np.sin(bearing), torch.float32),
            cos_bearing=tensor(np.cos(bearing), torch.float32),
            prevailing_from_deg=tensor(stats.prevailing_from_deg, torch.float32),
            fit_hours=tensor(stats.fit_hours, torch.long),
        )


class BatchSource(Protocol):
    """Batches of one run, on the device (M2's ``loader.source``)."""

    @property
    def dims(self) -> Dims: ...

    @property
    def context(self) -> StaticContext: ...

    def batches(
        self,
        origins: np.ndarray,
        batch_size: int,
        *,
        shuffle: bool,
        generator: torch.Generator | None,
    ) -> Iterator[Batch]:
        """Batches over ``origins`` (``[O]`` gold time indices), in order unless
        ``shuffle``; the last one may be smaller."""
        ...

    def to_cf(self, pred: Tensor, origin: Tensor) -> Tensor:
        """``[B, H, N]`` forecasts in the target scale → capacity factor, using
        only what is known at each ``origin`` ``[B]`` (causal, D-039)."""
        ...
