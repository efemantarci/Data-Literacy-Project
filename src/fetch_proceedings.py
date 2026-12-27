"""Download CVPR 2021-2026 and ICML 2021-2022 papers and save their text.

Run from the project root:
    python -m pip install -r requirements.txt
    python src/fetch_proceedings_new.py                                      # everything
    python src/fetch_proceedings_new.py --venue cvpr_2024                    # one venue
    python src/fetch_proceedings_new.py --venue cvpr_2024 --max-batches 1    # quick check, 50 papers

You can leave it running. If it stops, run the same command to continue:
finished batches are skipped.

Output:
    data/metadata/<venue>_manifest.json          paper IDs, titles and PDF URLs
    data/text/blocks/<venue>/batch_0000.parquet  one row per page: paper_id, page, text
    data/logs/<venue>_failed.txt                 papers or supplements that failed
"""

import argparse
import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin
import pandas as pd
import pymupdf
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
BATCH_SIZE = 50
DOWNLOAD_THREADS = 4
MAX_ATTEMPTS = 8
# Use the same User-Agent for index and PDF requests.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36"
    )
}

# The venue, its source ("cvpr" or "pmlr"), and its index URL
VENUES = [
    ("cvpr_2021", "cvpr", "https://openaccess.thecvf.com/CVPR2021?day=all"),
    ("cvpr_2022", "cvpr", "https://openaccess.thecvf.com/CVPR2022?day=all"),
    ("cvpr_2023", "cvpr", "https://openaccess.thecvf.com/CVPR2023?day=all"),
    ("cvpr_2024", "cvpr", "https://openaccess.thecvf.com/CVPR2024?day=all"),
    ("cvpr_2025", "cvpr", "https://openaccess.thecvf.com/CVPR2025?day=all"),
    ("cvpr_2026", "cvpr", "https://openaccess.thecvf.com/CVPR2026?day=all"),
    ("icml_2021", "pmlr", "https://proceedings.mlr.press/v139/"),
    ("icml_2022", "pmlr", "https://proceedings.mlr.press/v162/"),
]

pause_until = 0.0  # Shared by all threads: nobody sends a request before this time

def get(url: str) -> requests.Response | None:
    global pause_until
    for attempt in range(MAX_ATTEMPTS):
        time.sleep(max(0, pause_until - time.time()))
        wait = min(15 * 2**attempt, 600)
        try:
            response = requests.get(url, headers=HEADERS, timeout=60)
        except requests.RequestException:
            response = None
            time.sleep(wait)
            continue

        if response.status_code in (401, 403):
            raise SystemExit(f"The site refused access (HTTP {response.status_code}): {url}")
        
        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isdigit() else max(wait, 60)
            if time.time() > pause_until:
                tqdm.write(f"Rate limit reached, all downloads wait {wait}s")
            pause_until = max(pause_until, time.time() + wait)
        elif response.status_code >= 500:
            time.sleep(wait)
        else:
            return response

    if response is not None and response.status_code == 429:
        raise SystemExit("Still rate limited. Run the same command later to continue.")
    return None

def get_pdf(url: str) -> bytes | None:
    response = get(url)
    if response is not None and response.status_code == 200 and response.content.startswith(b"%PDF"):
        return response.content
    return None

def download_paper(paper: dict) -> tuple[dict, bytes | None, bytes | None]:
    main_pdf = get_pdf(paper["pdf_url"])
    supp_pdf = get_pdf(paper["supp_url"]) if main_pdf and paper["supp_url"] else None
    return paper, main_pdf, supp_pdf

def parse_cvpr(index_html: str) -> list[dict]:
    base = "https://openaccess.thecvf.com"
    page = BeautifulSoup(index_html, "html.parser")
    papers = []

    # A title (dt) is followed by authors and download links (dd).
    for heading in page.find_all("dt", class_="ptitle"):
        title = " ".join(heading.get_text().split())
        pdf_url = ""
        supp_url = ""

        # Stop at the next title so we never use another paper's supplement.
        for section in heading.next_siblings:
            if section.name == "dt":
                break
            if section.name != "dd":
                continue
            for link in section.find_all("a", href=True):
                href = link["href"]
                if not href.endswith(".pdf"):
                    continue
                if "/papers/" in href:
                    pdf_url = urljoin(base, href)
                elif "/supplemental/" in href:
                    supp_url = urljoin(base, href)

        if pdf_url:
            papers.append({
                "paper_id": Path(pdf_url).stem,
                "title": title,
                "pdf_url": pdf_url,
                "supp_url": supp_url,
            })
    return papers

def parse_pmlr(index_html: str) -> list[dict]:
    page = BeautifulSoup(index_html, "html.parser")
    papers = []

    for paper in page.find_all("div", class_="paper"):
        title = paper.find("p", class_="title")
        main = paper.find("a", string="Download PDF", href=True)
        supplement = paper.find("a", string="Supplementary PDF", href=True)
        if not title or not main:
            continue

        papers.append({
            "paper_id": Path(main["href"]).stem,
            "title": " ".join(title.get_text().split()),
            "pdf_url": main["href"],
            "supp_url": supplement["href"] if supplement else "",
        })
    return papers

def get_paper_list(source: str, index_url: str, manifest_file: Path) -> list[dict]:
    if manifest_file.exists():
        return json.loads(manifest_file.read_text())

    response = get(index_url)
    if response is None or response.status_code != 200:
        raise SystemExit(f"Could not open {index_url}")
    papers = parse_cvpr(response.text) if source == "cvpr" else parse_pmlr(response.text)
    if not papers:
        raise SystemExit(f"No papers found: {index_url}")
    manifest_file.write_text(json.dumps(papers))
    return papers

def clean_block(text: str) -> str:
    # Normalize PDF characters such as the "ﬁ" ligature to "fi".
    text = unicodedata.normalize("NFKC", text)
    # Rejoin words split across lines, e.g. "train-\ning" becomes "training".
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return " ".join(text.split())

def extract_pages(pdf_bytes: bytes) -> list[str]:
    pages = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            paragraphs = []
            for block in page.get_text("blocks", sort=True):
                x0, y0, x1, y1, text, block_number, block_type = block
                if block_type == 0:  # Text block
                    paragraph = clean_block(text)
                    if paragraph:
                        paragraphs.append(paragraph)
            pages.append("\n\n".join(paragraphs))
    return pages

def extract_paper(paper: dict, main_pdf: bytes | None, supp_pdf: bytes | None) -> tuple[list[str], str]:
    if main_pdf is None:
        return [], "download failed"
    try:
        pages = extract_pages(main_pdf)
    except Exception as err:
        return [], f"bad PDF: {err}"
    if not any(pages):
        return [], "no text in PDF"

    # Supplements often contain the compute details, so their pages are added at the end.
    if not paper["supp_url"]:
        return pages, ""
    if supp_pdf is None:
        return pages, "supplement download failed"
    try:
        supp_pages = extract_pages(supp_pdf)
    except Exception as err:
        return pages, f"bad supplement: {err}"
    return pages + supp_pages, "" if any(supp_pages) else "no text in supplement"

def process_batch(batch: list[dict], batch_file: Path, failed_file: Path, bar: tqdm) -> None:
    rows, failures = [], []
    threads = ThreadPoolExecutor(DOWNLOAD_THREADS)
    try:
        # Text is extracted here while the threads download the next papers.
        for paper, main_pdf, supp_pdf in threads.map(download_paper, batch):
            pages, error = extract_paper(paper, main_pdf, supp_pdf)
            for page_number, text in enumerate(pages, start=1):
                rows.append({"paper_id": paper["paper_id"], "page": page_number, "text": text})
            if error:
                failures.append(f"{paper['paper_id']}\t{' '.join(error.split())}\n")
            bar.update()
    finally:
        threads.shutdown(cancel_futures=True)  # On Ctrl+C, do not start the remaining downloads

    if failures:
        with failed_file.open("a") as f:
            f.writelines(failures)
    if rows:
        # Write to a temporary file first, so a crash never leaves a half-written batch.
        tmp_file = batch_file.with_suffix(".tmp")
        pd.DataFrame(rows).to_parquet(tmp_file, index=False, compression="zstd")
        tmp_file.replace(batch_file)

def process_venue(venue: str, source: str, index_url: str, max_batches: int | None) -> None:
    text_dir = DATA_DIR / "text" / "blocks" / venue
    for folder in (text_dir, DATA_DIR / "metadata", DATA_DIR / "logs"):
        folder.mkdir(parents=True, exist_ok=True)

    papers = get_paper_list(source, index_url, DATA_DIR / "metadata" / f"{venue}_manifest.json")
    todo = []
    for start in range(0, len(papers), BATCH_SIZE):
        batch_file = text_dir / f"batch_{start // BATCH_SIZE:04d}.parquet"
        if not batch_file.exists():
            todo.append((papers[start:start + BATCH_SIZE], batch_file))

    papers_left = sum(len(batch) for batch, _ in todo)
    with tqdm(desc=venue, initial=len(papers) - papers_left, total=len(papers), unit="paper") as bar:
        for batch, batch_file in todo[:max_batches]:
            process_batch(batch, batch_file, DATA_DIR / "logs" / f"{venue}_failed.txt", bar)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--venue", choices=[venue for venue, _, _ in VENUES], help="default: all venues")
    parser.add_argument("--max-batches", type=int, help="stop after this many batches per venue")
    args = parser.parse_args()
    for venue, source, index_url in VENUES:
        if args.venue in (None, venue):
            process_venue(venue, source, index_url, args.max_batches)

if __name__ == "__main__":
    main()
