"""Download ICLR, NeurIPS (2021-2026) and ICML (2023-2026) papers from OpenReview, with review scores.

Put your OpenReview login in a file named .env in the project root:
    OPENREVIEW_USERNAME=...
    OPENREVIEW_PASSWORD=...

Run from the project root:
    python -m pip install -r requirements.txt
    python src/fetch_openreview.py                                      # everything
    python src/fetch_openreview.py --venue iclr_2024                    # one venue
    python src/fetch_openreview.py --venue iclr_2024 --max-batches 1    # quick check, 50 papers

You can leave it running. If it stops, run the same command to continue:
finished batches are skipped.

Output:
    data/metadata/<venue>_papers.parquet         paper ID, title, status, decision, review scores
    data/text/blocks/<venue>/batch_0000.parquet  one row per page: paper_id, page, text
    data/logs/<venue>_failed.txt                 papers that failed
"""

import argparse
import io
import os
import re
import time
import unicodedata
import zipfile
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import openreview
import pandas as pd
import pymupdf
from dotenv import load_dotenv
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
BATCH_SIZE = 50  # The new API sends up to 50 PDFs in one ZIP file
MAX_ATTEMPTS = 6
TIMEOUT = 180  # Seconds without any data before a request is tried again

# The venue, its OpenReview API version, and its OpenReview ID
VENUES = [
    ("iclr_2021", 1, "ICLR.cc/2021/Conference"),
    ("iclr_2022", 1, "ICLR.cc/2022/Conference"),
    ("iclr_2023", 1, "ICLR.cc/2023/Conference"),
    ("iclr_2024", 2, "ICLR.cc/2024/Conference"),
    ("iclr_2025", 2, "ICLR.cc/2025/Conference"),
    ("iclr_2026", 2, "ICLR.cc/2026/Conference"),
    ("neurips_2021", 1, "NeurIPS.cc/2021/Conference"),
    ("neurips_2022", 1, "NeurIPS.cc/2022/Conference"),
    ("neurips_2023", 2, "NeurIPS.cc/2023/Conference"),
    ("neurips_2024", 2, "NeurIPS.cc/2024/Conference"),
    ("neurips_2025", 2, "NeurIPS.cc/2025/Conference"),
    ("neurips_2026", 2, "NeurIPS.cc/2026/Conference"),
    ("icml_2023", 2, "ICML.cc/2023/Conference"),
    ("icml_2024", 2, "ICML.cc/2024/Conference"),
    ("icml_2025", 2, "ICML.cc/2025/Conference"),
    ("icml_2026", 2, "ICML.cc/2026/Conference"),
]

def connect(api: int):
    load_dotenv(ROOT / ".env")
    login = {"username": os.getenv("OPENREVIEW_USERNAME"), "password": os.getenv("OPENREVIEW_PASSWORD")}
    if not all(login.values()):
        raise SystemExit("Add OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD to the .env file.")
    if api == 1:
        client = openreview.Client(baseurl="https://api.openreview.net", **login)
    else:
        client = openreview.api.OpenReviewClient(baseurl="https://api2.openreview.net", **login)
    # Without a timeout, a lost connection (e.g. Wi-Fi or VPN change) would hang forever.
    client.session.request = partial(client.session.request, timeout=TIMEOUT)
    return client

def retry(request):
    """Run a request. Wait and try again after a rate limit or connection error."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return request()
        except Exception as err:
            message = str(err)
            if "Challenge" in message:
                raise SystemExit("OpenReview asks for a bot check. Try again in a few hours.")
            if attempt == MAX_ATTEMPTS or "NotFound" in message:
                raise
            wait = 60 * attempt
            # A rate limit error tells us when we may continue.
            if reset := re.search(r"resetTime\W+([\d:.TZ+-]+)", message):
                reset_time = datetime.fromisoformat(reset[1].replace("Z", "+00:00"))
                wait = max(5, (reset_time - datetime.now(timezone.utc)).total_seconds() + 5)
            tqdm.write(f"Waiting {wait:.0f}s: {message[:100]}")
            time.sleep(wait)

def download_batch(client, api: int, batch: pd.DataFrame) -> dict[str, bytes]:
    """Return {paper_id: PDF}. Papers that could not be downloaded are left out."""
    if api == 1:  # The old API sends one PDF per request
        pdfs = {}
        for paper_id in batch["paper_id"]:
            try:
                pdfs[paper_id] = retry(lambda: client.get_pdf(paper_id))
            except Exception as err:
                tqdm.write(f"{paper_id}: {str(err)[:100]}")
        return pdfs

    data = retry(lambda: client.get_attachment(field_name="pdf", ids=list(batch["paper_id"])))
    if data.startswith(b"%PDF"):  # A batch with a single paper is not zipped
        return {batch["paper_id"].iloc[0]: data}
    # File names start with the submission number, e.g. "75_A_Simple_Unified.pdf"
    paper_ids = dict(zip(batch["number"].astype(str), batch["paper_id"]))
    with zipfile.ZipFile(io.BytesIO(data)) as files:
        numbers = {name: name.split("_")[0] for name in files.namelist()}
        return {paper_ids[n]: files.read(name) for name, n in numbers.items() if n in paper_ids}

def get_value(content: dict, key: str):
    """The new API stores {"value": x} where the old API stores x."""
    value = content.get(key)
    return value.get("value") if isinstance(value, dict) else value

def get_status(decision: str | None, venue_id: str, paper_venue: str | None, invitation: str | None) -> str:
    label = f"{decision} {paper_venue} {invitation}".lower().replace("_", " ")
    if "desk reject" in label:
        return "desk_rejected"
    if "withdraw" in label:
        return "withdrawn"
    if "reject" in label:
        return "rejected"
    if label.startswith("accept") or paper_venue == venue_id:
        return "accepted"
    return "unknown"

def read_paper(note, venue_id: str) -> dict:
    """Collect the title, decision and review scores of one submission."""
    decision, scores = None, []
    details = note.details or {}
    for reply in details.get("directReplies") or details.get("replies") or []:
        kinds = reply.get("invitations") or [reply.get("invitation", "")]
        content = reply.get("content") or {}
        if any(kind.endswith("/Decision") for kind in kinds):
            decision = get_value(content, "decision")
        elif any(kind.endswith("/Official_Review") for kind in kinds):
            # The rating has a different name in some years. Example: "8: accept, good paper"
            rating = (get_value(content, "rating") or get_value(content, "recommendation")
                      or get_value(content, "overall_recommendation"))
            if score := re.match(r"\s*(\d+)", str(rating)):
                scores.append(int(score[1]))
    return {
        "paper_id": note.id,
        "number": note.number,
        "title": get_value(note.content, "title"),
        "status": get_status(decision, venue_id, get_value(note.content, "venueid"),
                             getattr(note, "invitation", None)),
        "decision": decision,
        "scores": scores,
        "mean_score": sum(scores) / len(scores) if scores else None,
    }

def get_papers(client, api: int, venue_id: str, papers_file: Path) -> pd.DataFrame:
    """Read all submissions from OpenReview, or from the saved file."""
    if papers_file.exists():
        return pd.read_parquet(papers_file)

    print("Reading the paper list and reviews, this can take several minutes...", flush=True)
    if api == 1:
        kinds, replies = ["Blind_Submission", "Withdrawn_Submission", "Desk_Rejected_Submission"], "directReplies"
    else:
        kinds, replies = [client.get_group(venue_id).content["submission_name"]["value"]], "replies"

    papers = {}
    for kind in kinds:
        notes = retry(lambda: client.get_all_notes(invitation=f"{venue_id}/-/{kind}", details=replies))
        papers.update({note.id: read_paper(note, venue_id) for note in notes if get_value(note.content, "pdf")})
    if not papers:
        raise SystemExit(f"No papers found for {venue_id}")

    table = pd.DataFrame(papers.values()).sort_values("number", ignore_index=True)
    save_parquet(table, papers_file)
    return table

def clean_block(text: str) -> str:
    # Normalize PDF characters such as the "ﬁ" ligature to "fi".
    text = unicodedata.normalize("NFKC", text)
    # Rejoin words split across lines, e.g. "train-\ning" becomes "training".
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return " ".join(text.split())

def extract_pages(pdf: bytes) -> list[str]:
    pages = []
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        for page in doc:
            blocks = page.get_text("blocks", sort=True)
            texts = [clean_block(block[4]) for block in blocks if block[6] == 0]  # 0 = text, 1 = image
            pages.append("\n\n".join(text for text in texts if text))
    return pages

def save_parquet(table: pd.DataFrame, path: Path) -> None:
    # Write to a temporary file first, so a crash never leaves a half-written file.
    tmp_file = path.with_suffix(".tmp")
    table.to_parquet(tmp_file, index=False, compression="zstd")
    tmp_file.replace(path)

def process_batch(client, api: int, batch: pd.DataFrame, batch_file: Path, failed_file: Path) -> None:
    """Download 50 papers, extract their text and save one Parquet file."""
    pdfs = download_batch(client, api, batch)
    rows, failures = [], []
    for paper_id in batch["paper_id"]:
        try:
            pages = extract_pages(pdfs[paper_id])
            error = "" if any(pages) else "no text in PDF"
        except KeyError:
            pages, error = [], "download failed"
        except Exception as err:
            pages, error = [], f"bad PDF: {err}"
        if error:
            failures.append(f"{paper_id}\t{' '.join(error.split())}\n")
            continue
        rows += [{"paper_id": paper_id, "page": i, "text": text} for i, text in enumerate(pages, start=1)]

    if failures:
        with failed_file.open("a") as f:
            f.writelines(failures)
    if rows:
        save_parquet(pd.DataFrame(rows), batch_file)

def process_venue(venue: str, api: int, venue_id: str, max_batches: int | None) -> None:
    text_dir = DATA_DIR / "text" / "blocks" / venue
    for folder in (text_dir, DATA_DIR / "metadata", DATA_DIR / "logs"):
        folder.mkdir(parents=True, exist_ok=True)

    client = connect(api)
    papers = get_papers(client, api, venue_id, DATA_DIR / "metadata" / f"{venue}_papers.parquet")
    todo = []
    for start in range(0, len(papers), BATCH_SIZE):
        batch_file = text_dir / f"batch_{start // BATCH_SIZE:04d}.parquet"
        if not batch_file.exists():
            todo.append((papers[start:start + BATCH_SIZE], batch_file))

    papers_left = sum(len(batch) for batch, _ in todo)
    with tqdm(desc=venue, initial=len(papers) - papers_left, total=len(papers), unit="paper") as bar:
        for batch, batch_file in todo[:max_batches]:
            process_batch(client, api, batch, batch_file, DATA_DIR / "logs" / f"{venue}_failed.txt")
            bar.update(len(batch))

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--venue", choices=[venue for venue, _, _ in VENUES], help="default: all venues")
    parser.add_argument("--max-batches", type=int, help="stop after this many batches per venue")
    args = parser.parse_args()

    for venue, api, venue_id in VENUES:
        if args.venue in (None, venue):
            process_venue(venue, api, venue_id, args.max_batches)

if __name__ == "__main__":
    main()
