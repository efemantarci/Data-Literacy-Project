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
1. **Compute landscape (main):** How much compute (GPU type, GPU count, training time)
   do papers at major ML venues report, and how has this changed from 2021 to 2026
   and across fields (general ML, vision, NLP, robotics)?
2. **Compute and acceptance (ICLR):** Is the amount of reported compute associated with
   acceptance or review scores at ICLR, where rejected submissions are public?
   - H1: Accepted ICLR papers report more compute (GPU count / hardware cost) than
     rejected papers, after controlling for year and research area.
   - Instead of a "minimum compute for acceptance", we compare the lower tail of the
     compute distribution (e.g. the share of 1-GPU papers) for accepted vs. rejected papers.
3. **Cost:** What does the reported compute cost in 2026 cloud prices
   (GPU count × hours × hourly price per GPU model)? Only for papers that report training time.
4. **Stretch goal — robotics:** Which robot platforms do CoRL papers use, and how does
   the share of real-robot vs. simulation-only papers change over time?

We study **association, not causation**.

## Data
All sources are open access. Text was extracted from every PDF; for CVPR the separate
supplementary PDF is appended to the main paper.

| Venue | Years | Source | Papers | Decisions |
|---|---|---|---:|---|
| ICLR | 2021–2026 | OpenReview | 50,132 | accepted, rejected, withdrawn, desk-rejected + reviews |
| NeurIPS | 2021–2026 | OpenReview | 26,951 | mostly accepted |
| ICML | 2021–2026 | PMLR / OpenReview | 16,825 | mostly accepted |
| CVPR | 2021–2026 | CVF Open Access | 15,710 | accepted |
| ACL (long) | 2021–2026 | ACL Anthology | 6,773 | accepted |
| CoRL | 2021–2026 | PMLR / OpenReview | 1,775 | accepted |
| **Total** | | | **118,166** | |

ICLR (14,848 accepted, 22,151 rejected, 12,057 withdrawn, 1,076 desk-rejected) is used for the
acceptance analysis; the other venues are used for descriptive trends.
PDFs (~3.35 GB of extracted text) are not stored in this repository; the scripts
re-download them.

## Feasibility (keyword scan over all 118,166 papers)
| Reported | Papers | Share |
|---|---:|---:|
| GPU type or count | 67,663 | 57.3% |
| GPU **and** training time (GPU-hours can be estimated) | 17,443 | 14.8% |
| GPU-hours stated explicitly | 5,736 | 4.9% |

Reporting rose from 35.5% (2021) to 66.1% (2026). In a 400-paper sample, the keyword
scan and the LLM extraction agreed on 96% of papers.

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
6. **Analysis:** trends by year and venue; logistic regression of ICLR acceptance on
   log compute, controlling for year, research area, number of authors and
   (if feasible) industry vs. academic affiliation; review scores as a secondary outcome.

## Known limitations
- We observe **reported** compute only; 43% of papers report no GPU, and reporting is
  not random (accepted ICLR papers report GPUs more often in every year).
- Accepted ICLR papers are camera-ready versions while rejected ones are submission
  versions; compute details may be added after acceptance. We will check this on a sample
  of submission vs. camera-ready versions.
- Papers usually report the final training run, not hyperparameter search or failed runs;
  reported compute is a lower bound.
- Only ICLR has public rejections, so acceptance results may not generalize to other venues.

## Repository structure
```
colab/      notebooks: fetch papers, extract text, LLM extraction
pipeline/   regex patterns, JSON schema, validation and analysis code
report/     LaTeX report
```

## Status
- [x] Collect papers and metadata (118,166 papers, 2021–2026)
- [x] Text extraction and keyword scan
- [x] LLM selection and feasibility test
- [ ] Full LLM extraction
- [ ] Gold-set validation
- [ ] Analysis, figures and report
