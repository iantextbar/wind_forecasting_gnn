"""Exploratory analysis of the data layers, used by the notebooks in ``src/notebooks``.

The notebooks stay thin: queries and checks live here so they are tested and can be
reused by the silver layer's validation. Every query reads only the columns it needs
and streams, because the local machine has little RAM (a full scan of the 83M-row
plant-detail table does not fit).
"""
