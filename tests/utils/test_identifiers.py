import polars as pl

from scripts.utils.identifiers import NO_CEG, normalize_ceg


def test_ons_and_aneel_spellings_of_a_ceg_agree():
    codes = pl.Series(
        [
            "EOL.CV.RN.030702-5.01",  # ONS
            "EOLCVRN030702-5-01",  # ANEEL SIGEL
            "eolcvrn030702-5-01",
        ]
    )

    normalized = pl.select(normalize_ceg(pl.lit(codes))).to_series()

    assert normalized.n_unique() == 1
    assert normalized[0] == "EOLCVRN030702501"


def test_sigel_codes_without_the_last_dash_match_their_ons_spelling():
    ons, sigel = "EOL.CV.BA.055451-0.01", "EOLCVBA055451-001"

    normalized = pl.select(normalize_ceg(pl.lit(pl.Series([ons, sigel])))).to_series()

    assert normalized[0] == normalized[1]


def test_conjunto_placeholder_and_empty_codes_become_null():
    codes = pl.Series([NO_CEG, "", None], dtype=pl.String)

    normalized = pl.select(normalize_ceg(pl.lit(codes))).to_series()

    assert normalized.null_count() == 3
