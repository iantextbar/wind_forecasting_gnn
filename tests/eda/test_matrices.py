from datetime import datetime

import polars as pl

from scripts.eda.matrices import node_regions


def test_node_regions_split_south_from_northeast_and_drop_solar():
    fc = pl.LazyFrame(
        {
            "id_ons": ["A", "B", "C", "S"],
            "id_estado": ["RS", "RN", "MA", "RS"],
            "nom_tipousina": ["Eólica", "Eólica", "Eólica", "Solar"],
            "din_instante": [datetime(2022, 1, 1)] * 4,
        }
    )

    regions = node_regions(fc, datetime(2022, 1, 1), datetime(2023, 1, 1))

    assert regions.rows() == [
        ("A", "RS", "Sul"),
        ("B", "RN", "Nordeste"),
        ("C", "MA", "Nordeste"),
    ]
