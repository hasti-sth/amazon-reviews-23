# PROJECT_CARD

## 1. Track and Subset
- **Track B:** Amazon Reviews'23, category `Musical_Instruments`
  (3.0M ratings and 213.6K items in the full category; official dataset page: https://amazon-reviews-2023.github.io/).
- **Subset:** *keyboard family* (piano / keyboard / organ; at least 49 keys when the title states a key count) as the main subset, and
  *electric guitars* as a second subset for testing generalization (distribution shift).
  Synthesizers without "keyboard" or "piano" in the main title phrase, MIDI controllers, and all accessories are out of scope.
- **Selection rule:** keyword rules on the *head phrase* of the product title (the text before "with", "for", "bundle", commas
  and parentheses), whole-word matching with accessory and other-instrument exclusion lists. The rules and their 55 unit tests are in
  `notebooks/01_data_understanding.ipynb`; the subset was frozen before any modeling.
  Of 183,052 Musical Instruments items, 2,133 were accepted as keyboard family and 6,249 as electric guitars.
- **Size (EDA working copy; raw data are never modified):** 8,382 products (2,133 keyboard family, 6,249 electric guitar), 93,085 reviews, 85,660 users.
- **Filter quality (manual audit):** random sample of 40 accepted titles per subset: precision 87.5% (35/40) for keyboards and
  92.5% (37/40) for guitars. Errors: sheet music/books, a foot rest and 25-key MIDI controllers (keyboard); DIY guitar kits and a
  loose guitar body (guitar). The filter is a heuristic; the remaining noise is reported as a limitation.
- **Why this subset:** I know the domain (piano), and the full category is too large for my machine.

## 2. Working Title
Do Review Texts and Star Ratings Agree? Predicting Star Ratings and Detecting Text-Rating Mismatch in Amazon Keyboard and Guitar Reviews.

## 3. Real Problem / Decision
Buyers and stores need to know which reviews can be trusted. A review whose text is clearly negative but carries 5 stars may be a
mistake or misleading. Flagging such reviews can support **review ranking and moderation** (as a signal for human review,
never for automatic removal).

## 4. Unit of Analysis and Prediction
- **Analysis and prediction unit:** one review.
- **Splitting unit:** product (`parent_asin`). There are only about 1.09 reviews per user (5.6% of users have two or more), so users
  rarely repeat, while products repeat a lot (see item 10).

## 5. Target Population
Amazon reviews (mostly English) of keyboard-family and electric-guitar products in the Musical Instruments category, written
between 2000-01-11 and 2023-09-08. A language check (langdetect, sample of 10,000) found 98.1% English among texts longer than
20 characters; about 1% of reviews are detected as Spanish (partly real Spanish, partly misdetected short English texts such as
"As described"). All reviews are kept and the non-English share is reported. Review texts also contain `[[VIDEOID:...]]`
placeholders (1.1% of reviews), which are removed in a derived text column (the raw text is untouched), and HTML markup
(16.3% of reviews contain tags such as `<br />`, 2.3% HTML entities), which is stripped in the Phase 2 preprocessing pipeline.

## 6. Main Question
How well can a review's star rating be predicted from its text and structured information, and which reviews show a mismatch
between text and stars?

## 7. Target Variable
- **Primary:** star rating (1-5), column `rating` of the review file (regression).
- **Secondary:** 3-class version: negative (1-2), neutral (3), positive (4-5).
- Ratings are strongly skewed: 64.1% five-star, 8.9% one-star, mean 4.21.

## 8. Baselines
**Definitions (in Phase 3 every baseline is fit on the training split only and evaluated on validation/test data):**
- **B0 (constant median):** predict the training median rating (expected: 5 stars).
- **B1 (constant mean):** predict the training mean rating (reference for RMSE).
- **B2 (majority class):** for the 3-class version.
- **B3 (lexicon sentiment, no training):** VADER compound score on the review text, mapped to 1-5 stars with thresholds chosen on
  the training split. This is the simple "text only" reference for the main question.

**Phase 1 reference values (descriptive only).** To judge how hard the task is, B0 and B1 were computed on the *whole* EDA working copy
(raw data minus exact duplicates; 93,085 reviews, before any split). They are not evaluation results and are not used to select anything:
- B0 (always 5 stars): MAE 0.792, RMSE 1.512, accuracy 0.641.
- B1 (always 4.21 stars): MAE 1.015, RMSE 1.288, accuracy 0.151 (rounded prediction).

**Phase 3.** All baselines are recomputed with the training split only (median, mean, majority class, VADER thresholds) and
evaluated on validation and test data; those numbers replace the Phase 1 reference values.

*Rationale:* because of the skew, always predicting 5 already gives 64% accuracy; any model must beat B0 on MAE and macro-F1.

## 9. Evaluation Metrics (fixed before modeling)
- **Regression:** primary MAE; also RMSE and R^2.
- **3-class:** primary macro-F1; also per-class precision/recall and the confusion matrix. Accuracy is reported only as a reference.
- **Mismatch detection:** precision of flagged reviews on a manually checked sample (about 100 reviews).
- **Uncertainty:** bootstrap over *products* (not over reviews) for confidence intervals.
- These metrics will not be changed after seeing test results.

## 10. Train / Validation / Test Plan
- Exact duplicates (user + product + text; 1,061 found in Phase 1) are excluded before splitting. In Phase 1 this rule is applied only to the
  EDA working copy; in Phase 2 it becomes a logged step of the reproducible preprocessing pipeline.
- **Split by product** (`parent_asin`), 70/15/15, fixed seed 42, stratified on rating where possible (StratifiedGroupKFold);
  cross-validation with GroupKFold on train+validation. The test set stays locked until the final evaluation.
- *Why by product:* the median product has 2 reviews but the largest has 3,050, the top 1% of products hold 40.0% of all
  reviews and the top-10 products hold 14.9%. A random row split would put 95.6% of test reviews on products already seen in
  training (0.0% with a product split).
- Report the share of very large products in each split; report any user overlap between splits (657 users reviewed both
  instrument types).
- **Shift scenarios (Phase 5):** train on keyboards and test on guitars; train on earlier years and test on later years
  (note: monthly review counts drop sharply after March 2023, probably incomplete recent coverage).
- Every learned preprocessing step (TF-IDF vocabulary, scaler, imputer, feature selection) is fit on the training split only.

## 11. Leakage Risks
- `average_rating` / `rating_number`: product-page snapshots that include the target review and later ones (Spearman correlation
  with the review rating 0.20; my reviews cover a median of 50% of `rating_number`) -> **not used as features**.
- Same product in train and test -> group split by `parent_asin`.
- Duplicate or near-duplicate reviews -> exact duplicates removed; near-duplicates checked in Phase 2.
- Star count written in the text ("5 stars"): 2.6% of reviews (2,459) -> sensitivity analysis with these mentions masked.
- `helpful_vote` accumulates after posting (mean 48.5 votes for reviews of 2000, 0.75 for 2023) -> not used as a feature.
- Preprocessing fit on all data -> avoided (fit on training only).
- Pretrained models trained on Amazon Reviews'23 (e.g., BLaIR, sentiment models fine-tuned on it) may have seen test reviews -> avoided, or
  disclosed and tested separately.
- `price` is a 2023 crawl-time snapshot, not the price at review time -> kept with a `has_price` flag and interpreted carefully
  (only 19.4% of products have a price, but 51.1% of reviews can be linked to one).

## 12. Unsupervised / Pattern Discovery
TF-IDF on review text -> TruncatedSVD (noise reduction and visualization) -> k-means. The number of clusters is chosen by
silhouette and stability (adjusted Rand index across seeds and subsamples), not by how the plot looks. Clusters are interpreted by
top terms (sound, keys, build quality, price, shipping, ...) and related to rating, instrument type, and price.

## 13. Extended Component (multimodal: text + structured)
- **Modalities:** (1) review text; (2) structured data: `verified_purchase` (87.9% of reviews), review length, price / `has_price`
  (51.1%), instrument type, review year, and whether the review has user images (7.6%, used only as a flag).
- **Models:** structured-only, text-only, and a fusion model (TF-IDF features + scaled structured features), with a modality ablation
  overall and per instrument type.
- **Mismatch analysis:** with out-of-fold text-based predictions, a review is "mismatched" when |predicted - actual| >= 2 stars; about 100 flagged reviews are
  checked by hand to report precision.
- **Optional (if time):** aspect-level sentiment (sound, keys, build quality, price) as exploration.
- If an LLM is used: fixed prompt, a non-LLM baseline (B3 / TF-IDF), human validation on a sample, and logging in `AI_USAGE.md`.

## 14. Ethics, Privacy and Bias
- **Privacy:** `user_id` is a pseudonymous identifier; no attempt is made to identify people. Review texts may contain personal details,
  so only a few short examples are shown in reports.
- **License:** the official repository code is MIT; no explicit license for the review content was found on the official pages.
  Raw data is not redistributed (`data/` is in `.gitignore`) and is used for coursework only.
- **Bias:** self-selection of reviewers, J-shaped rating distribution, mostly English, US marketplace, and differences between keyboard and
  guitar reviews. Fake or incentivized reviews cannot be detected with this data.
- **Misuse risk:** a model that flags "untrustworthy" reviews could suppress legitimate ones (sarcasm, non-native English, very short
  reviews). Output must be used as a signal for human review, never for automatic removal.
- **Causality:** all findings are predictive associations; no causal claims.
