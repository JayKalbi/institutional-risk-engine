# Dataset Handling

This repository strictly conforms to dataset reproducible research practices. The LendingClub dataset (2007-2018Q4) is required for full pipeline execution but is intentionally **excluded** from version control due to GitHub repository constraints, copyright, and file size limits.

## Required Local Files

The following files must be present locally for execution but will NOT be found on GitHub:

### Raw Data
- `data/raw/accepted_2007_to_2018Q4.csv.gz` - The original LendingClub dataset.

### Processed Data
- `data/processed/train.parquet` - Processed training set (2012–2013).
- `data/processed/val.parquet` - Processed validation set (2014).
- `data/processed/test.parquet` - Processed testing set (2015).

## Reproducibility

The ingestion code and reproducibility manifest needed to regenerate these processed datasets are preserved within the repository. To re-generate the processed `train.parquet`, `val.parquet`, and `test.parquet` locally, ensure you have the raw file and execute the ingestion pipeline as specified in the Phase 1 instructions.
