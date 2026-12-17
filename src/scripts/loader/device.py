"""Gold of one run as tensors on the device, sliced into windows by index (D-008).

Every hour of gold's axis is kept, so a window is an index into these tensors and
gold's time indices stay valid. Inputs are scaled once here, with the run's
fitted values; the target stays in capacity factor and is put in the model's
scale per batch, because the MW scale depends on the origin (``loader.source``).

Only ``targets/training`` is read: the main score target ``targets/measured``
never reaches the device, so it cannot reach a batch (D-022).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from scripts.gold.channels import published_by_now
from scripts.loader.calendar import ENCODING_NAMES, encodings
from scripts.loader.features import FeatureSource, feature_groups
from scripts.loader.fit import CAPACITY, LoaderFit, check_roles
from scripts.loader.transforms import WIND_KEYS, capacity_known, lagged
from scripts.loader.view import GoldView

if TYPE_CHECKING:
    from scripts.conf.schema import DataConfig

logger = logging.getLogger(__name__)

EXISTS = "inputs/exists"


def feature_names(cfg: DataConfig) -> tuple[str, ...]:
    """The F channels of ``Batch.x``, in order (``loader.features``)."""
    names = [name for group in feature_groups(cfg) for name in group.names]
    if repeated := sorted({n for n in names if names.count(n) > 1}):
        raise ValueError(f"input channels listed twice: {repeated}")

    return tuple(names)


@dataclass(frozen=True)
class DeviceGold:
    """Hourly tensors of a run over gold's whole time axis (T hours, N nodes).

    Attributes:
        x: ``[T, N, F]`` float32, scaled inputs (``feature_names``), finite: 0
            where a value is missing (D-040).
        exists: ``[T, N]`` bool, the group has published by that hour.
        wind: ``[T, N, 2]`` float32, ERA5 u, v at 100 m (m/s) known at each hour:
            gold's at t − ``era5_lag_hours`` (D-023); NaN where there is none.
        calendar: ``[T, C]`` float32, ``loader.calendar.encodings``.
        target: ``[T, N]`` float32, training target (capacity factor); 0 where
            missing.
        target_mask: ``[T, N]`` bool, True where ``target`` is a real value.
        capacity: ``[T, N]`` float32, capacity known at each hour (MW):
            ``transforms.capacity_known``.
        capacity_published: ``[T, N]`` bool, the node has published a capacity by
            that hour; before that, ``capacity`` is the fitted assumption.
        feature_names: the F input channels.
        calendar_names: the C calendar encodings.
    """

    x: Tensor
    exists: Tensor
    wind: Tensor
    calendar: Tensor
    target: Tensor
    target_mask: Tensor
    capacity: Tensor
    capacity_published: Tensor
    feature_names: tuple[str, ...]
    calendar_names: tuple[str, ...]

    @property
    def hours(self) -> int:
        return self.x.shape[0]

    @property
    def nbytes(self) -> int:
        """Bytes the tensors take on the device."""
        return sum(
            t.element_size() * t.nelement()
            for f in fields(self)
            if isinstance(t := getattr(self, f.name), Tensor)
        )


def to_device(
    view: GoldView,
    fitted: LoaderFit,
    cfg: DataConfig,
    device: torch.device | str = "cpu",
) -> DeviceGold:
    """Build the run's tensors from ``view`` with values fitted in ``fitted``.

    Args:
        cfg: the ``data`` config: ``inputs``, ``capacity_history_half_lives_hours``,
            ``era5_lag_hours``, ``weather_features``, ``local_hour_feature``,
            ``stats.target``.
    """
    check_roles(cfg)
    if fitted.stats.node_ids != view.node_ids:
        raise ValueError("the loader was fitted on another node set than the view")
    names = feature_names(cfg)
    channels = fitted.stats.channels
    wind = np.stack(
        [lagged(view.array(key), cfg.era5_lag_hours) for key in WIND_KEYS], axis=-1
    )

    source = FeatureSource(view=view, channels=channels, wind=wind)
    x = np.stack(
        [c for group in feature_groups(cfg) for c in group.columns(source)], axis=-1
    )

    target = view.array(cfg.stats.target)
    target_mask = np.isfinite(target)
    capacity = capacity_known(view.array(CAPACITY), fitted.capacity_mw)
    published = published_by_now(np.isfinite(view.array(CAPACITY)))

    def tensor(array: np.ndarray, dtype: torch.dtype) -> Tensor:
        # On the CPU a tensor shares its array's memory: the view's arrays are
        # read-only copies of gold's memory-mapped files, so those are copied
        # rather than aliased.
        owned = np.require(array, requirements=("C_CONTIGUOUS", "WRITEABLE"))
        return torch.as_tensor(owned, dtype=dtype, device=device)

    gold = DeviceGold(
        x=tensor(x, torch.float32),
        exists=tensor(view.array(EXISTS), torch.bool),
        wind=tensor(wind, torch.float32),
        calendar=tensor(encodings(view.time), torch.float32),
        target=tensor(np.where(target_mask, target, 0.0), torch.float32),
        target_mask=tensor(target_mask, torch.bool),
        capacity=tensor(capacity, torch.float32),
        capacity_published=tensor(published, torch.bool),
        feature_names=names,
        calendar_names=ENCODING_NAMES,
    )
    logger.info(
        "gold on %s: %d hours × %d nodes × %d channels (%s), %.1f MB",
        device,
        gold.hours,
        len(view.node_ids),
        len(names),
        ", ".join(names),
        gold.nbytes / 2**20,
    )
    return gold
