"""From gold to model batches: node view, ranges and origins, fitted statistics,
transforms, device tensors and batch sources (D-041, MODEL_PLAN §B).

The numpy modules (``view``, ``ranges``, ``stats``, ``calendar``, ``synthetic``)
import without torch, so fitted baselines and evaluation run where torch is absent.
Only ``batch`` and the modules built on it need torch.
"""
