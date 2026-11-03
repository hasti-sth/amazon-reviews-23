# AI_USAGE

## Policy

I have used AI tools (Claude and DeepSeek) to support my learning, project planning, code review, debugging, and documentation.

The project direction, dataset selection, research question, and major analytical decisions were made by me. I executed the code on the actual dataset, reviewed the results, and made decisions based on the findings. AI-generated or AI-assisted contributions are explicitly identified below.

## Division of Work (Phase 1)

**AI-assisted contributions (primarily drafted or generated with Claude, then reviewed and executed by me):**

- The final version of `01_data_understanding.ipynb`, including title-based filtering rules, unit tests, data-quality audits, visualizations, and LaTeX tables.
- The draft of `PROJECT_CARD.md` (sections 8–14 and the final version).
- The initial structure and draft content of `phase1.tex`, `README.md`, and `data/README.md`.

**My contributions:**

- Selecting Path B, the Musical Instruments category, keyboards and electric guitars, and the research question concerning review ratings versus review text.
- Downloading the dataset and setting up the project structure and repository.
- Running the notebook on the full dataset multiple times and reviewing the outputs.
- Identifying issues, providing execution results for debugging, and reviewing proposed changes.
- Managing the repository, including Git commits and tags.
- Manually inspecting product-title samples (40 products from each subset) and making the final decision on the filtering rules.

## Usage Log

| Date | Tool | Purpose | Main Prompt (Summary) | Validation | Limitations / Changes Made |
|---|---|---|---|---|---|
| 1405-07-24 | Claude | Project path selection and Phase 1 planning | "Should I choose Path A or B? What exactly is required in Phase 1?" | Re-read the course PDF and compared the suggestions with the requirements checklist. | Adjusted the recommendation based on my own interests. |
| 1405-07-26 | DeepSeek | Loading data in Python | "How can I load and merge two JSONL files (reviews and metadata) in Python?" | Tested the suggested `pd.read_json(lines=True)` and `merge` approach. | The initial approach caused a `MemoryError`, so I implemented chunk-based reading. |
| 1405-07-26 | DeepSeek | Product category filtering | "How can I separate piano and electric guitar products?" | Tested title-based filtering and negative keyword lists on product samples. | Adjusted the negative keywords based on actual product samples. |
| 1405-07-27 | DeepSeek | Debugging filters and reading large files | "Inspect 30 excluded samples; I am getting a MemoryError." | Reviewed the samples and the suggested chunk-based reading approach. | Applied and tested the changes. |
| 1405-07-27 | DeepSeek | Missing-value analysis | "How can I calculate and save the percentage of missing values in each column before removing anything?" | Tested the suggested `isna().mean()` code and CSV export. | Chose the threshold and retained `price` with a `has_price` indicator. |
| 1405-07-28 | Claude | Notebook review and leakage detection | "Review my notebook and identify potential problems." | Identified and corrected the `stand` substring matching issue in `standard`. | Some suggestions were refined using more precise unit tests. |
| 1405-07-28 | Claude | Drafting PROJECT_CARD sections 1–7 | "Write the first seven sections of the project card." | Replaced draft figures with values from my notebook outputs. | Revised the text based on my own judgment. |
| 1405-07-29 | Claude | Research question and target variable selection | "How should I define the research question and objective?" | Compared the options with the Phase 3 and Phase 4 requirements in the course PDF. | I made the final decision to use research question Q1. |
| 1405-08-01 | Claude | VS Code, Git/GitHub, and repository setup | "How should I upload and organize the project files on GitHub?" | Followed the instructions and verified the results on GitHub. | — |
| 1405-08-03 | Claude | Data provenance and licensing | Provided source links and asked whether additional information was needed. | Checked the linked sources, the data collection methodology (Appendix B of the paper), and licensing information. | No explicit license for the review content was found, so this limitation was documented. |
| 1405-08-05 | Claude | Notebook restructuring | "Prepare a complete and clean notebook." | The notebook was tested on synthetic data; I ran it multiple times on the actual dataset and reviewed the outputs. | Revised the filtering rules based on manual sample audits. |
| 1405-08-06 | Claude | Debugging a `PermissionError` | "Why am I getting this error?" | Moved the project to `C:\AmazonProject` and verified that file writing worked. | The initial OneDrive diagnosis was incomplete; the actual issue was folder permissions. |
| 1405-08-06 | Claude | Drafting PROJECT_CARD sections 8–14 | "Complete the project card." | Compared the reported figures with `reports/phase1_key_numbers.json` and notebook outputs. | Final filtering accuracy counts required additional verification. |
| 1405-08-06 | Claude | Phase 1 LaTeX report drafting | "Prepare the Phase 1 report in LaTeX." | Compared the report figures with notebook outputs, filled in my name and student ID, and compiled the report locally. | Figures and visualizations were based on notebook outputs. |
| 1405-08-09 | Claude | Reviewing feedback and improving data-quality checks | "Is this feedback correct, and what should we do?" | Compared the feedback with the official Phase 1 requirements, reran the revised notebook on the full dataset, and reviewed the outputs. | Identified that all data-type checks returned zero issues and approximately 16% of reviews contained HTML tags. HTML cleaning was deferred to Phase 2. |

## Models Used Within the Project

No language model or machine learning model was used as part of the actual data analysis in Phase 1.

If an LLM is incorporated into the methodology in later phases, its model and version, fixed prompt, non-LLM baseline, and sample-based human validation will be documented in this file.