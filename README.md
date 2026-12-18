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
OpenReview (https://openreview.net)
CVF Open Access (https://openaccess.thecvf.com)
ACL Anthology (https://aclanthology.org)
PMLR (https://proceedings.mlr.press)


| Venue | Years | Source | Papers | Decisions |
|---|---|---|---:|---|
| ICLR | 2021–2026 | OpenReview | 50,132 | accepted, rejected, withdrawn, desk-rejected + reviews |
| NeurIPS | 2021–2026 | OpenReview | 26,951 | mostly accepted |
| ICML | 2021–2026 | PMLR / OpenReview | 16,825 | mostly accepted |
| CVPR | 2021–2026 | CVF Open Access | 15,710 | accepted |
| **Total** | | | **118,166** | |

ICLR (14,848 accepted, 22,151 rejected, 12,057 withdrawn, 1,076 desk-rejected) is used for the
acceptance analysis; the other venues are used for descriptive trends.

## Method
1. **Collection:** OpenReview API (metadata, decisions, reviews, PDFs); CVF, ACL Anthology
   and PMLR proceedings pages.
2. **Text extraction:** PyMuPDF over the full PDF including appendices (about half of
   compute statements appear only in the appendix).
3. **Compute extraction:** a regex pre-filter selects hardware-related passages, then
   `Qwen3.5-9B` (vLLM, strict JSON schema) extracts GPU type, count, training time,
   CPUs and robots, each with a quoted evidence sentence that is checked against the text.
4. **Validation:** hand-labelled gold set of ~100 papers (precision / recall); cross-check
   against a stronger model (Gemini, 97% recall and precision on 136 papers).
5. **Normalization:** two-tier compute measure:
   - hardware tier for all reporting papers (GPU count × model, e.g. 8 × A100);
   - cost tier for papers with training time (GPU-hours × 2026 cloud price per GPU model).
6. **Analysis:** 
## Known limitations
- We observe **reported** compute only; around 43% of papers report no GPU.
- Accepted ICLR papers are camera-ready versions while rejected ones are submission
  versions; compute details may be added after acceptance. We do not care about if the compute was added later after acceptance since we assume reported compute hours is not a direct criteria for acceptance.
- Papers usually report the final training run, not hyperparameter search or failed runs;
  reported compute is a lower bound.

## Tasks

- downloading the papers
- metadata and seperation
- llm pipeline & validation

## Deadline 

We should get our initial results until 8th of January.


## Status
- [x] Collect papers and metadata (118,166 papers, 2021–2026)
- [ ] Text extraction and keyword scan
- [ ] LLM selection and feasibility test
- [ ] Full LLM extraction
- [ ] Gold-set validation (CVPR)
- [ ] Analysis, figures and report
