"""Streamlit tool: 50 random ICLR papers (1 random page each), PDF vs extracted text.

Run from the project root:
    streamlit run src/check_iclr_blocks.py
"""

import os
import random
from pathlib import Path
import openreview
import pandas as pd
import pymupdf
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
BLOCKS_DIR = ROOT / "data" / "text" / "blocks"
NUM_PAPERS = 50
API_V1_VENUES = {"iclr_2021", "iclr_2022", "iclr_2023"}

@st.cache_resource
def get_clients() -> dict[int, object]:
    load_dotenv(ROOT / ".env")
    login = {
        "username": os.getenv("OPENREVIEW_USERNAME"),
        "password": os.getenv("OPENREVIEW_PASSWORD"),
    }
    return {
        1: openreview.Client(baseurl="https://api.openreview.net", **login),
        2: openreview.api.OpenReviewClient(baseurl="https://api2.openreview.net", **login),
    }

@st.cache_data
def sample_pages(seed: int) -> list[dict]:
    """Pick 50 random ICLR papers and 1 random page from each."""
    rng = random.Random(seed)
    batch_files = sorted(BLOCKS_DIR.glob("iclr_*/batch_*.parquet"))
    if not batch_files:
        return []

    seen, samples = set(), []
    remaining = list(batch_files)
    while len(samples) < NUM_PAPERS and remaining:
        batch_file = rng.choice(remaining)
        df = pd.read_parquet(batch_file)
        candidates = [pid for pid in df["paper_id"].unique() if pid not in seen]
        if not candidates:
            remaining.remove(batch_file)
            continue
        paper_id = rng.choice(candidates)
        seen.add(paper_id)

        pages = df[df["paper_id"] == paper_id]
        row = pages.iloc[rng.randrange(len(pages))]
        samples.append({
            "venue": batch_file.parent.name,
            "paper_id": paper_id,
            "page": int(row["page"]),
            "text": str(row["text"]),
        })
    return samples

@st.cache_data(show_spinner="Downloading original PDF...")
def load_pdf_page(venue: str, paper_id: str, page_num: int) -> tuple[bytes | None, int | None, str | None]:
    """Download the paper from OpenReview API and render the given 1-indexed page as PNG."""
    try:
        clients = get_clients()
        if venue in API_V1_VENUES:
            pdf_bytes = clients[1].get_pdf(paper_id)
        else:
            pdf_bytes = clients[2].get_attachment(field_name="pdf", id=paper_id)

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            if not (1 <= page_num <= len(doc)):
                return None, len(doc), f"Page {page_num} out of range (PDF has {len(doc)} pages)."
            png = doc[page_num - 1].get_pixmap(dpi=150).tobytes("png")
            return png, len(doc), None
    except Exception as err:
        return None, None, str(err)

st.set_page_config(page_title="ICLR PDF vs Extracted", layout="wide")

if "seed" not in st.session_state:
    st.session_state.seed = random.randint(0, 10**6)
if "idx" not in st.session_state:
    st.session_state.idx = 0

samples = sample_pages(st.session_state.seed)
if not samples:
    st.error("No parquet files found under data/text/blocks/iclr_*.")
    st.stop()

# Top navigation
c1, c2, c3 = st.columns([1, 1, 4])
if c1.button("← Previous") and st.session_state.idx > 0:
    st.session_state.idx -= 1
if c2.button("Next →") and st.session_state.idx < len(samples) - 1:
    st.session_state.idx += 1

item = samples[st.session_state.idx]
png, total_pages, error = load_pdf_page(item["venue"], item["paper_id"], item["page"])
pdf_url = f"https://openreview.net/pdf?id={item['paper_id']}#page={item['page']}"
page_info = f"{item['page']} / {total_pages}" if total_pages else str(item["page"])

c3.markdown(
    f"**#{st.session_state.idx + 1} / {len(samples)}** &nbsp;|&nbsp; "
    f"`{item['venue']}` &nbsp;|&nbsp; `{item['paper_id']}` &nbsp;|&nbsp; "
    f"**Original PDF Page {page_info}** &nbsp;|&nbsp; [Open PDF ↗]({pdf_url})"
)

left, right = st.columns(2)
with left:
    st.subheader("Original PDF")
    if png:
        st.image(png)
    else:
        st.error(f"Could not download PDF: {error}")

with right:
    st.subheader("Extracted Text")
    st.text_area(
        "extracted",
        item["text"],
        height=850,
        key=f"text_{st.session_state.seed}_{st.session_state.idx}",
        label_visibility="collapsed",
    )
