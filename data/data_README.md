# Data

(This file belongs in `data/README.md`.)

## Source
Amazon Reviews'23 (McAuley Lab, UCSD). Cite: Hou et al. (2024), arXiv:2403.03952.
Collection (paper, Appendix B): user-centric crawl. User IDs were sampled from public Amazon pages and all review pages of each
sampled user were collected. Item metadata was re-parsed from HTML product pages. Observational data; reviewers self-selected.

## Files used (category Musical_Instruments)
- `Musical_Instruments.jsonl.gz` (reviews) -> `data/raw/`
- `meta_Musical_Instruments.jsonl.gz` (item metadata) -> `data/raw/`
Download links: the "Grouped by Category" table on https://amazon-reviews-2023.github.io/ (review and meta links of `Musical_Instruments`).

## Subset construction
Notebook: `notebooks/01_data_understanding.ipynb`
1. Filter item metadata (`main_category = Musical Instruments`) with title rules on the *head phrase* of the title
   (keyboard family: piano / keyboard / organ, >= 49 keys when stated; electric guitars); accessories and other instruments excluded.
2. Stream the review file and keep reviews whose `parent_asin` is in the selected items.
3. Build the *EDA working copy*: exclude exact duplicates (same user, product and text). Raw files are never modified; the formal,
   reproducible cleaning pipeline is implemented in Phase 2.
4. Outputs are written to `data/processed/` (not committed): `reviews_eda.parquet`, `items_eda.parquet`.

Result (EDA working copy): 8,382 products (2,133 keyboard family, 6,249 electric guitar), 93,085 reviews, 85,660 users,
2000-01-11 to 2023-09-08. Manual precision audit of the filter: 87.5% (keyboard), 92.5% (guitar).

## License / usage
The official repository code is MIT; no explicit license for the review content was found on the official pages.
Raw data is not redistributed; it is used for coursework only.

## Known limitations
- Review coverage per item is incomplete (user-based sampling); recent months are probably under-represented.
- `price` is a crawl-time (2023) snapshot; `average_rating` / `rating_number` come from the product page, not from the sampled reviews.
- The title filter is a heuristic (see audit above).
