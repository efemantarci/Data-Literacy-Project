# Does Compute and Equipment Cost Affect Acceptance?

**Data Literacy 2026 — Group 04**
Efe Feyzi Mantaroğlu · Lee Yu-Chang · Deniz Gülal · Gülay Oklan

## Motivation
Top ML venues receive more submissions every year, and many papers now train on
clusters of modern GPUs. If the amount of compute behind a paper is linked to its
chance of acceptance, groups with limited resources are at a disadvantage.
We measure how much compute and hardware ML papers report, how this changed between
2021 and 2026, and whether it is associated with acceptance.

## Research questions
1. How much compute does an ML paper use on average and how much does it translate to dollars?.
2. Is there a correlation between the amount of compute used and acceptance?
3. Is there a minimum amount of compute needed to get a paper accepted?

## Data
All sources are open access. 
- OpenReview (https://openreview.net)
- CVF Open Access (https://openaccess.thecvf.com)
- PMLR (https://proceedings.mlr.press)


| Venue | Years | Source | Papers | Decisions |
|---|---|---|---:|---|
| ICLR | 2021–2026 | OpenReview | 50000~| accepted, rejected, withdrawn, desk-rejected + reviews |
| NeurIPS | 2021–2026 | OpenReview | 27000~| mostly accepted |
| ICML | 2021–2026 | PMLR / OpenReview | 17000~ | mostly accepted |
| CVPR | 2021–2026 | CVF Open Access | 50000~ | accepted |
| **Total** | | | **120000~** | |

ICLR is used for the acceptance analysis; the other venues are used for descriptive trends.

## Method
1. **Collection:** OpenReview API (metadata, decisions, reviews, PDFs); CVF, ACL Anthology
   and PMLR proceedings pages.
2. **Text extraction:** PyMuPDF over the full PDF including appendices
3. **Compute extraction:** a regex pre-filter selects hardware-related passages, then
   an LLM extracts GPU type, count, training time, CPUs, each with an evidence sentence that can be checked against the text.
4. **Validation:** CVPR papers will be used as the gold dataset to validate the extraction pipeline since compute is reported with submission.
5. **Normalization:** two-tier compute measure:
   - hardware tier for all reporting papers (GPU count × model, e.g. 8 × A100);
   - cost tier for papers with training time (GPU-hours × 2026 cloud price per GPU model).
6. **Analysis:** Will be defined after data collection.
## Known limitations
- We observe **reported** compute only; most papers do not report GPU.
- Accepted ICLR papers are camera-ready versions while rejected ones are submission
versions; compute details may be added after acceptance. We do not care about if the compute was added later after acceptance since we assume reported compute hours is not a direct criteria for acceptance.
- Papers usually report the final training run, not hyperparameter search or failed runs; reported compute is a lower bound.

## Tasks

- downloading the papers
- metadata and seperation
- llm pipeline & validation

## Deadline 

We plan to get our initial results until 8th of January.


## Status
- [x] Collect papers and metadata (2021–2026)
- [ ] Text extraction and keyword scan
- [ ] LLM selection and feasibility test
- [ ] Full LLM extraction
- [ ] Gold-set validation (CVPR)
- [ ] Analysis, figures and report
