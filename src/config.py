"""Shared project settings for the notebook, the Streamlit app and the tests.

Every path is built from the project root, so the code runs on any computer
without editing paths (relative file paths, master prompt rule 5).
"""
from pathlib import Path

# Project root = the folder that contains this "src" folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Folders
DATA_RAW = PROJECT_ROOT / "data" / "raw"              # original Zenodo files, never edited
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"  # files written by the notebook
OUTPUTS = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS / "figures"                     # saved charts
TABLES_DIR = OUTPUTS / "tables"                       # saved result tables
MODELS_DIR = OUTPUTS / "models"                       # saved pipelines (joblib)

# Original files from Zenodo record 18163306 (version 3), kept with their Zenodo names
RAW_CSV = DATA_RAW / "CE_survey_recoded.CSV"
CODEBOOK_XLSX = DATA_RAW / "CE_survey_codebook.xlsx"
QUESTIONNAIRE_PDF = DATA_RAW / "Survey_Data in Brief_English.pdf"
CSV_ENCODING = "cp1252"   # Windows-1252, not UTF-8 (checked again in Phase 01)

# Modelling constants used in every phase
RANDOM_STATE = 42
TEST_SIZE = 0.20          # 80/20 development/test split
CV_FOLDS = 5              # stratified k-fold cross-validation inside the development set

# Target confirmed in Phase 02: Q27 item 4, 1 = "would consider purchasing refurbished products more"
TARGET = "27.4future_refurb"
