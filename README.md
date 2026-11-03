# Amazon Reviews: Do Review Texts and Star Ratings Agree? (Keyboards & Guitars)

Course project (Data Analysis, Fall 1405). The project predicts the star rating of Amazon reviews from their text and structured
data, and looks for reviews whose text and stars disagree. Subset: keyboard family (main) and electric guitars (shift test) from
Amazon Reviews'23, category `Musical_Instruments`.

## Repository layout
- `PROJECT_CARD.md`: problem definition, data subset, baselines, split plan, leakage and ethics.
- `AI_USAGE.md`: log of AI tool usage and how each result was validated.
- `notebooks/`: analysis notebooks (outputs are saved in the notebooks).
- `reports/`: tables (CSV/JSON) and `reports/phase1/` (LaTeX report and PDF).
- `figures/`: figures used in the reports.
- `data/`: not committed; see `data/README.md` for how to download and rebuild the subset.

## Data
- Source: https://amazon-reviews-2023.github.io/ (category `Musical_Instruments`).
- Raw data is NOT in this repository. Download instructions and the subset rule: `data/README.md`.

## How to run
1. `pip install -r requirements.txt`
2. Download the two files described in `data/README.md` into `data/raw/`.
3. Run `notebooks/01_data_understanding.ipynb` from top to bottom (Restart & Run All; reading the review file takes a few minutes).
   It creates `data/processed/`, `figures/`, the CSV/JSON files in `reports/` and the LaTeX tables in `reports/phase1/tables/`.
4. Build the report (after step 3): `cd reports/phase1 && pdflatex phase1.tex` (run twice).

Main seed: 42.

## Status
- [x] Phase 1 - problem definition, data understanding, quality audit, EDA (tag: `phase-1`)
- [ ] Phase 2 - preprocessing pipeline, features, unsupervised discovery
- [ ] Phase 3 - modeling and evaluation design
- [ ] Phase 4 - interpretability and extended analysis
- [ ] Phase 5 - robustness, final report and video
