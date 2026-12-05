"""Plant identifiers shared by ONS and ANEEL tables.

A plant's CEG (Código Único do Empreendimento de Geração) is written differently by
each publisher: ONS ``EOL.CV.RN.030702-5.01``, ANEEL SIGEL ``EOLCVRN030702-5-01``,
and some SIGEL codes drop the dash before the last two digits
(``EOLCVBA055451-001``). Only the letters and digits carry information, and they
sit in fixed positions, so removing everything else gives one comparable key.
"""

from __future__ import annotations

import polars as pl

# ONS marks conjuntos, which have no CEG, with this placeholder.
NO_CEG = "-"


def normalize_ceg(expr: pl.Expr) -> pl.Expr:
    """CEG reduced to its upper-case letters and digits; null for missing codes."""
    cleaned = expr.str.to_uppercase().str.replace_all(r"[^A-Z0-9]", "")
    return pl.when(cleaned.str.len_chars() > 0).then(cleaned).otherwise(None)
