"""Loading the original survey files exactly as published on Zenodo."""
import hashlib

import pandas as pd

from src import config


def md5_checksum(path, chunk_size=1 << 20):
    """Return the MD5 checksum of a file (used to prove the raw files are unchanged)."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(path=config.RAW_CSV):
    """Read the recoded survey CSV with its Windows-1252 encoding. The file itself is never modified."""
    return pd.read_csv(path, encoding=config.CSV_ENCODING)


def load_codebook(path=config.CODEBOOK_XLSX):
    """Read the official codebook: one row per CSV column with its question text and value codes."""
    codebook = pd.read_excel(path)
    codebook.columns = ["variable", "stata_name", "description", "values"]
    return codebook
