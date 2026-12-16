"""A stand-in fitted model for composing configs in the loader tests.

In its own module, so Hydra imports it by a name no other test folder shares
(every folder has a ``conftest``).
"""

from __future__ import annotations


class Probe:
    """A fitted model taking nothing: lets ``compose`` run before any model
    exists in ``conf/model/``."""
