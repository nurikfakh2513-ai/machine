# Data sources and attribution

## Dataset

Klöckner, C.A. (2025) *Survey data on consumer circular economy behaviours: Focus on repair, reuse, recycling, refurbishment, and sharing in electronics and furniture across Germany, Italy, India and South Africa*. Version v3 [Data set]. Zenodo. https://doi.org/10.5281/zenodo.18163306

- **Data collection:** Altamash Bashir.
- **Data curation:** Lena Senft.
- **Institution:** Norwegian University of Science and Technology (NTNU), Department of Psychology.
- **Funding:** European Commission, Horizon Europe project CIRCOMOD, grant agreement 101056868.
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/

## Data article

Bashir, A., Senft, L. and Klöckner, C.A. (2026) 'Survey data on consumer circular economy behaviours: Focus on repair, reuse, recycling, refurbishment, and sharing in electronics and furniture across Germany, Italy, India and South Africa', *Data in Brief*, 66, 112885. https://doi.org/10.1016/j.dib.2026.112885

The article's data availability statement cites version 2 of the Zenodo record (https://doi.org/10.5281/zenodo.17641408). This project uses version 3.

## Files in `data/raw/`

| File | Content |
|---|---|
| `CE_survey_recoded.CSV` | Recoded survey responses, one row per respondent |
| `CE_survey_codebook.xlsx` | Variable names, question wording and codes |
| `Survey_Data in Brief_English.pdf` | English questionnaire |

The files keep their Zenodo names and are not edited. Phase 01 records the CSV's MD5 checksum and compares it with the one shown on Zenodo.

## Changes made

None of the original files is changed. All cleaning, recoding and feature engineering happens in the notebook, which writes its results to `data/processed/` and `outputs/`.
