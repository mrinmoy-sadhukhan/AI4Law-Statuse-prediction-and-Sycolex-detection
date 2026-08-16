"""
Multi-source IPC scraper / section-wise KB builder.

Goal:
- Use India Code HTML (saved local file preferred) for section catalog + section URLs.
- Use MULTIPLE official PDFs/local PDFs for raw_text extraction.
- Extract section-wise text, illustrations, PDF page numbers, and quality flags.
- Merge candidates across PDFs and keep best text per section.

Install:
    pip install requests beautifulsoup4 lxml pandas pymupdf tqdm

Example Windows one-line:
    python scrape_ipc_multisource.py --html_file "data/statutes/ipc_scrape/source/ipc_indiacode_page.html" --pdf_url "https://www.mha.gov.in/sites/default/files/2025-11/5IPC1860_27022023.pdf" --pdf_url "https://www.indiacode.nic.in/repealedfileopen?rfilename=A1860-45.pdf" --out_dir data/statutes/ipc_multisource

You can also pass local PDFs:
    python scrape_ipc_multisource.py --html_file "...html" --pdf_file "data/source_pdfs/ipc1.pdf" --pdf_file "data/source_pdfs/ipc2.pdf" --out_dir data/statutes/ipc_multisource
"""

import argparse
import csv
import hashlib
import json
import re
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin

import fitz  # PyMuPDF
import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry


DEFAULT_IPC_PAGE_URL = "https://www.indiacode.nic.in/handle/123456789/12850?locale=en"

DEFAULT_IPC_PDF_URLS = [
    "https://www.mha.gov.in/sites/default/files/2025-11/5IPC1860_27022023.pdf",
    "https://www.indiacode.nic.in/repealedfileopen?rfilename=A1860-45.pdf",
    #"https://www.indiacode.nic.in/bitstream/123456789/4219/1/THE-INDIAN-PENAL-CODE-1860.pdf",
    "https://www.indiacode.nic.in/bitstream/123456789/15289/1/ipc_act.pdf",
    "https://www.indiacode.nic.in/bitstream/123456789/15290/1/ipc.pdf",
    "https://i4c.mha.gov.in/theme/resources/actRule/The%20Indian%20Penal%20Code%201860.pdf",
]

DEFAULT_REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Referer": "https://www.google.com/",
}


# ============================================================
# Data classes
# ============================================================

@dataclass
class SectionCatalogItem:
    law: str
    section: str
    title: str
    chapter_no: str
    chapter: str
    subheading: str
    section_url: str
    source_url: str


@dataclass
class PDFSource:
    source_id: str
    source_url: str
    local_pdf_path: str
    source_type: str  # url/local/default
    sha256: str


@dataclass
class SectionCandidate:
    section: str
    title_hint: str
    raw_text: str
    clean_text: str
    source_page: str
    source_url: str
    source_id: str
    word_count: int
    has_illustration: bool
    illustrations: str
    candidate_score: float
    candidate_notes: str


@dataclass
class IPCSectionRow:
    law: str
    section: str
    title: str
    chapter: str
    chapter_no: str
    subheading: str
    raw_text: str
    clean_text: str
    has_illustration: bool
    illustrations: str
    source_page: str
    source_url: str
    section_url: str
    quality_flag: str
    notes: str
    merged_from_sources: str
    alternative_sources_json: str
    chapter_source: str
    chapter_confidence: str
    chapter_notes: str


# ============================================================
# Helpers
# ============================================================

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def clean_space(text: str) -> str:
    if text is None:
        return ""
    text = str(text)
    text = text.replace("\x00", " ").replace("\x0c", " ")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def clean_for_kb(text: str) -> str:
    text = clean_space(text)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def save_text(text: str, path: Path):
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8", errors="ignore")


def save_jsonl(rows: List[dict], path: Path):
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            json.dump(row, f, ensure_ascii=False, default=str)
            f.write("\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_section(sec: str) -> str:
    if sec is None:
        return ""
    sec = str(sec).upper().strip()
    sec = sec.replace("SECTION", "")
    sec = sec.replace("SEC.", "")
    sec = sec.replace("SEC", "")
    sec = sec.replace("IPC", "")
    sec = sec.replace("INDIANPENALCODE", "")
    sec = sec.replace(" ", "")
    sec = sec.replace("-", "")
    sec = sec.strip("[]().—–-:")

    m = re.match(r"^(\d{1,3})([A-Z]{0,2})$", sec)
    if not m:
        return ""
    num = int(m.group(1))
    suffix = m.group(2)
    if num < 1 or num > 511:
        return ""
    return f"{num}{suffix}"


def section_sort_key(sec: str):
    m = re.match(r"^(\d+)([A-Z]*)$", str(sec))
    if not m:
        return 9999, str(sec)
    return int(m.group(1)), m.group(2)


def title_case_law_heading(text: str) -> str:
    text = clean_for_kb(text)
    text = text.replace("AND", "and")
    text = text.replace("OF ", "Of ")
    text = text.title()
    text = text.replace("And", "and")
    text = text.replace("Of", "of")
    return text


# ============================================================
# Deterministic IPC chapter/subheading fallback
# ============================================================

def canon_heading(s: str) -> str:
    """Canonical comparison for headings with OCR/spacing repairs."""
    if s is None:
        return ""
    s = str(s).lower()
    repairs = {
        "navyand": "navy and",
        "offencesby": "offences by",
        "offencesrelating": "offences relating",
        "offencesaffectingthe": "offences affecting the",
        "affectingthe": "affecting the",
        "relatingto": "relating to",
        "insultand": "insult and",
        "decencyand": "decency and",
        "committeoffences": "commit offences",
        "attempts of commit": "attempts to commit",
        "or criminal intimidation": "of criminal intimidation",
        "defense": "defence",
    }
    for a, b in repairs.items():
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


IPC_CHAPTER_TITLES = {
    "CHAPTER I": "INTRODUCTION",
    "CHAPTER II": "GENERAL EXPLANATIONS",
    "CHAPTER III": "OF PUNISHMENTS",
    "CHAPTER IV": "GENERAL EXCEPTIONS",
    "CHAPTER V": "OF ABETMENT",
    "CHAPTER VA": "CRIMINAL CONSPIRACY",
    "CHAPTER VI": "OF OFFENCES AGAINST THE STATE",
    "CHAPTER VII": "OF OFFENCES RELATING TO THE ARMY, NAVY AND AIR FORCE",
    "CHAPTER VIII": "OF OFFENCES AGAINST THE PUBLIC TRANQUILLITY",
    "CHAPTER IX": "OF OFFENCES BY OR RELATING TO PUBLIC SERVANTS",
    "CHAPTER IXA": "OF OFFENCES RELATING TO ELECTIONS",
    "CHAPTER X": "OF CONTEMPTS OF THE LAWFUL AUTHORITY OF PUBLIC SERVANTS",
    "CHAPTER XI": "OF FALSE EVIDENCE AND OFFENCES AGAINST PUBLIC JUSTICE",
    "CHAPTER XII": "OF OFFENCES RELATING TO COIN AND GOVERNMENT STAMPS",
    "CHAPTER XIII": "OF OFFENCES RELATING TO WEIGHTS AND MEASURES",
    "CHAPTER XIV": "OF OFFENCES AFFECTING THE PUBLIC HEALTH, SAFETY, CONVENIENCE, DECENCY AND MORALS",
    "CHAPTER XV": "OF OFFENCES RELATING TO RELIGION",
    "CHAPTER XVI": "OF OFFENCES AFFECTING THE HUMAN BODY",
    "CHAPTER XVII": "OF OFFENCES AGAINST PROPERTY",
    "CHAPTER XVIII": "OF OFFENCES RELATING TO DOCUMENTS AND TO PROPERTY MARKS",
    "CHAPTER XIX": "OF THE CRIMINAL BREACH OF CONTRACTS OF SERVICE",
    "CHAPTER XX": "OF OFFENCES RELATING TO MARRIAGE",
    "CHAPTER XXA": "OF CRUELTY BY HUSBAND OR RELATIVES OF HUSBAND",
    "CHAPTER XXI": "OF DEFAMATION",
    "CHAPTER XXII": "OF CRIMINAL INTIMIDATION, INSULT AND ANNOYANCE",
    "CHAPTER XXIII": "OF ATTEMPTS TO COMMIT OFFENCES",
}

_CANON_CHAPTER_TITLES = {canon_heading(v): v for v in IPC_CHAPTER_TITLES.values()}

KNOWN_SUBHEADINGS = {
    canon_heading(x): x for x in [
        "Of the Right of Private Defence",
        "Of offences affecting life",
        "Of the causing of Miscarriage, of Injuries to unborn Children, of the Exposure of Infants, and of the concealment of Births",
        "Of Hurt",
        "Of wrongful restraint and wrongful confinement",
        "Of Criminal Force and Assault",
        "Of Kidnapping, Abduction, Slavery and Forced Labour",
        "Sexual offences",
        "Of Unnatural offences",
        "Of Theft",
        "Of Extortion",
        "Of Robbery and Dacoity",
        "Of Criminal Misappropriation of Property",
        "Of Criminal Breach of Trust",
        "Of the Receiving of Stolen Property",
        "Of Cheating",
        "Of Fraudulent Deeds and Dispositions of Property",
        "Of Mischief",
        "Of Criminal Trespass",
        "Of Property and Other Marks",
        "Of Currency-Notes and Bank-Notes",
        "Of Defamation",
        "Of Criminal Intimidation, Insult and Annoyance",
        "Of Attempts to Commit Offences",
    ]
}

IPC_RANGES: List[Tuple[str, str, str, int, int]] = [
    ("CHAPTER I", "INTRODUCTION", "", 1, 5),
    ("CHAPTER II", "GENERAL EXPLANATIONS", "", 6, 52),
    ("CHAPTER III", "OF PUNISHMENTS", "", 53, 75),
    ("CHAPTER IV", "GENERAL EXCEPTIONS", "", 76, 95),
    ("CHAPTER IV", "GENERAL EXCEPTIONS", "Of the Right of Private Defence", 96, 106),
    ("CHAPTER V", "OF ABETMENT", "", 107, 120),
    ("CHAPTER VA", "CRIMINAL CONSPIRACY", "", 120, 120),
    ("CHAPTER VI", "OF OFFENCES AGAINST THE STATE", "", 121, 130),
    ("CHAPTER VII", "OF OFFENCES RELATING TO THE ARMY, NAVY AND AIR FORCE", "", 131, 140),
    ("CHAPTER VIII", "OF OFFENCES AGAINST THE PUBLIC TRANQUILLITY", "", 141, 160),
    ("CHAPTER IX", "OF OFFENCES BY OR RELATING TO PUBLIC SERVANTS", "", 161, 171),
    ("CHAPTER IXA", "OF OFFENCES RELATING TO ELECTIONS", "", 171, 171),
    ("CHAPTER X", "OF CONTEMPTS OF THE LAWFUL AUTHORITY OF PUBLIC SERVANTS", "", 172, 190),
    ("CHAPTER XI", "OF FALSE EVIDENCE AND OFFENCES AGAINST PUBLIC JUSTICE", "", 191, 229),
    ("CHAPTER XII", "OF OFFENCES RELATING TO COIN AND GOVERNMENT STAMPS", "", 230, 263),
    ("CHAPTER XIII", "OF OFFENCES RELATING TO WEIGHTS AND MEASURES", "", 264, 267),
    ("CHAPTER XIV", "OF OFFENCES AFFECTING THE PUBLIC HEALTH, SAFETY, CONVENIENCE, DECENCY AND MORALS", "", 268, 294),
    ("CHAPTER XV", "OF OFFENCES RELATING TO RELIGION", "", 295, 298),
    ("CHAPTER XVI", "OF OFFENCES AFFECTING THE HUMAN BODY", "Of offences affecting life", 299, 311),
    ("CHAPTER XVI", "OF OFFENCES AFFECTING THE HUMAN BODY", "Of the causing of Miscarriage, of Injuries to unborn Children, of the Exposure of Infants, and of the concealment of Births", 312, 318),
    ("CHAPTER XVI", "OF OFFENCES AFFECTING THE HUMAN BODY", "Of Hurt", 319, 338),
    ("CHAPTER XVI", "OF OFFENCES AFFECTING THE HUMAN BODY", "Of wrongful restraint and wrongful confinement", 339, 348),
    ("CHAPTER XVI", "OF OFFENCES AFFECTING THE HUMAN BODY", "Of Criminal Force and Assault", 349, 358),
    ("CHAPTER XVI", "OF OFFENCES AFFECTING THE HUMAN BODY", "Of Kidnapping, Abduction, Slavery and Forced Labour", 359, 374),
    ("CHAPTER XVI", "OF OFFENCES AFFECTING THE HUMAN BODY", "Sexual offences", 375, 376),
    ("CHAPTER XVI", "OF OFFENCES AFFECTING THE HUMAN BODY", "Of Unnatural offences", 377, 377),
    ("CHAPTER XVII", "OF OFFENCES AGAINST PROPERTY", "Of Theft", 378, 382),
    ("CHAPTER XVII", "OF OFFENCES AGAINST PROPERTY", "Of Extortion", 383, 389),
    ("CHAPTER XVII", "OF OFFENCES AGAINST PROPERTY", "Of Robbery and Dacoity", 390, 402),
    ("CHAPTER XVII", "OF OFFENCES AGAINST PROPERTY", "Of Criminal Misappropriation of Property", 403, 404),
    ("CHAPTER XVII", "OF OFFENCES AGAINST PROPERTY", "Of Criminal Breach of Trust", 405, 409),
    ("CHAPTER XVII", "OF OFFENCES AGAINST PROPERTY", "Of the Receiving of Stolen Property", 410, 414),
    ("CHAPTER XVII", "OF OFFENCES AGAINST PROPERTY", "Of Cheating", 415, 420),
    ("CHAPTER XVII", "OF OFFENCES AGAINST PROPERTY", "Of Fraudulent Deeds and Dispositions of Property", 421, 424),
    ("CHAPTER XVII", "OF OFFENCES AGAINST PROPERTY", "Of Mischief", 425, 440),
    ("CHAPTER XVII", "OF OFFENCES AGAINST PROPERTY", "Of Criminal Trespass", 441, 462),
    ("CHAPTER XVIII", "OF OFFENCES RELATING TO DOCUMENTS AND TO PROPERTY MARKS", "", 463, 477),
    ("CHAPTER XVIII", "OF OFFENCES RELATING TO DOCUMENTS AND TO PROPERTY MARKS", "Of Property and Other Marks", 478, 489),
    ("CHAPTER XVIII", "OF OFFENCES RELATING TO DOCUMENTS AND TO PROPERTY MARKS", "Of Currency-Notes and Bank-Notes", 489, 489),
    ("CHAPTER XIX", "OF THE CRIMINAL BREACH OF CONTRACTS OF SERVICE", "", 490, 492),
    ("CHAPTER XX", "OF OFFENCES RELATING TO MARRIAGE", "", 493, 498),
    ("CHAPTER XXA", "OF CRUELTY BY HUSBAND OR RELATIVES OF HUSBAND", "", 498, 498),
    ("CHAPTER XXI", "OF DEFAMATION", "Of Defamation", 499, 502),
    ("CHAPTER XXII", "OF CRIMINAL INTIMIDATION, INSULT AND ANNOYANCE", "Of Criminal Intimidation, Insult and Annoyance", 503, 510),
    ("CHAPTER XXIII", "OF ATTEMPTS TO COMMIT OFFENCES", "Of Attempts to Commit Offences", 511, 511),
]

IPC_LETTER_SECTION_OVERRIDES: Dict[str, Tuple[str, str, str]] = {
    "120A": ("CHAPTER VA", "CRIMINAL CONSPIRACY", ""),
    "120B": ("CHAPTER VA", "CRIMINAL CONSPIRACY", ""),
    "171A": ("CHAPTER IXA", "OF OFFENCES RELATING TO ELECTIONS", ""),
    "171B": ("CHAPTER IXA", "OF OFFENCES RELATING TO ELECTIONS", ""),
    "171C": ("CHAPTER IXA", "OF OFFENCES RELATING TO ELECTIONS", ""),
    "171D": ("CHAPTER IXA", "OF OFFENCES RELATING TO ELECTIONS", ""),
    "171E": ("CHAPTER IXA", "OF OFFENCES RELATING TO ELECTIONS", ""),
    "171F": ("CHAPTER IXA", "OF OFFENCES RELATING TO ELECTIONS", ""),
    "171G": ("CHAPTER IXA", "OF OFFENCES RELATING TO ELECTIONS", ""),
    "171H": ("CHAPTER IXA", "OF OFFENCES RELATING TO ELECTIONS", ""),
    "171I": ("CHAPTER IXA", "OF OFFENCES RELATING TO ELECTIONS", ""),
    "489A": ("CHAPTER XVIII", "OF OFFENCES RELATING TO DOCUMENTS AND TO PROPERTY MARKS", "Of Currency-Notes and Bank-Notes"),
    "489B": ("CHAPTER XVIII", "OF OFFENCES RELATING TO DOCUMENTS AND TO PROPERTY MARKS", "Of Currency-Notes and Bank-Notes"),
    "489C": ("CHAPTER XVIII", "OF OFFENCES RELATING TO DOCUMENTS AND TO PROPERTY MARKS", "Of Currency-Notes and Bank-Notes"),
    "489D": ("CHAPTER XVIII", "OF OFFENCES RELATING TO DOCUMENTS AND TO PROPERTY MARKS", "Of Currency-Notes and Bank-Notes"),
    "489E": ("CHAPTER XVIII", "OF OFFENCES RELATING TO DOCUMENTS AND TO PROPERTY MARKS", "Of Currency-Notes and Bank-Notes"),
    "498A": ("CHAPTER XXA", "OF CRUELTY BY HUSBAND OR RELATIVES OF HUSBAND", ""),
}


def section_base_number(sec: str) -> int:
    m = re.match(r"^(\d+)", str(sec).upper().replace("-", "").replace(" ", ""))
    return int(m.group(1)) if m else -1


def fallback_chapter_by_section(sec: str) -> Dict[str, str]:
    sec = str(sec).upper().replace("-", "").replace(" ", "")
    if sec in IPC_LETTER_SECTION_OVERRIDES:
        ch_no, ch, sub = IPC_LETTER_SECTION_OVERRIDES[sec]
        return {"chapter_no": ch_no, "chapter": ch, "subheading": sub, "chapter_source": "range_override"}
    n = section_base_number(sec)
    if n < 0:
        return {"chapter_no": "", "chapter": "", "subheading": "", "chapter_source": "missing"}
    candidates = []
    for ch_no, ch, sub, start, end in IPC_RANGES:
        if start <= n <= end:
            specificity = 1 if sub else 0
            span = end - start
            candidates.append((specificity, -span, ch_no, ch, sub))
    if not candidates:
        return {"chapter_no": "", "chapter": "", "subheading": "", "chapter_source": "missing"}
    candidates.sort(reverse=True)
    _, _, ch_no, ch, sub = candidates[0]
    return {"chapter_no": ch_no, "chapter": ch, "subheading": sub, "chapter_source": "range_fallback"}


def normalize_known_chapter_title(chapter_no: str, observed_title: str = "") -> str:
    chapter_no = str(chapter_no or "").upper().strip()
    if chapter_no in IPC_CHAPTER_TITLES:
        return IPC_CHAPTER_TITLES[chapter_no]
    c = canon_heading(observed_title)
    return _CANON_CHAPTER_TITLES.get(c, title_case_law_heading(observed_title))


def normalize_known_subheading(line: str) -> str:
    c = canon_heading(line)
    return KNOWN_SUBHEADINGS.get(c, title_case_law_heading(line))


def safe_filename(s: str, max_len: int = 80) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
    return s[:max_len].strip("_") or "source"


# ============================================================
# HTTP / source loading
# ============================================================

def build_requests_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(DEFAULT_REQUEST_HEADERS)
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=1.5,
        status_forcelist=[403, 429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def http_get(url: str, timeout: int = 90, session: Optional[requests.Session] = None) -> requests.Response:
    if session is None:
        session = build_requests_session()
    last_error = None
    for attempt in range(3):
        try:
            r = session.get(url, timeout=timeout, allow_redirects=True)
            if r.status_code in {403, 429} and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            last_error = e
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"HTTP request failed for {url}: {last_error}")


def load_html(ipc_page_url: str, cache_html_path: Path, html_file: Optional[str]) -> Tuple[str, str]:
    if html_file:
        path = Path(html_file)
        if not path.exists():
            raise FileNotFoundError(f"HTML file not found: {path}")
        print(f"[HTML] Loading local India Code HTML: {path}")
        html = path.read_text(encoding="utf-8", errors="ignore")
        save_text(html, cache_html_path)
        return html, ipc_page_url

    print(f"[WEB] Fetching IPC page: {ipc_page_url}")
    r = http_get(ipc_page_url)
    save_text(r.text, cache_html_path)
    return r.text, r.url


def prepare_pdf_sources(
    pdf_urls: List[str],
    pdf_files: List[str],
    out_pdf_dir: Path,
    use_default_urls: bool,
) -> List[PDFSource]:
    ensure_dir(out_pdf_dir)
    session = build_requests_session()
    sources: List[PDFSource] = []
    seen_hashes = set()

    all_urls = []
    if use_default_urls:
        all_urls.extend(DEFAULT_IPC_PDF_URLS)
    all_urls.extend([u for u in pdf_urls if u])

    # Local PDFs first, because user-provided exact copies are important.
    for i, file_path in enumerate(pdf_files, start=1):
        p = Path(file_path)
        if not p.exists():
            print(f"[WARN] Local PDF missing: {p}")
            continue
        dest = out_pdf_dir / f"local_{i:02d}_{safe_filename(p.name)}"
        if dest.resolve() != p.resolve():
            shutil.copy2(p, dest)
        h = sha256_file(dest)
        if h in seen_hashes:
            print(f"[PDF] Skipping duplicate local PDF: {p}")
            continue
        seen_hashes.add(h)
        sources.append(PDFSource(
            source_id=f"local_{i:02d}",
            source_url=str(p),
            local_pdf_path=str(dest),
            source_type="local",
            sha256=h,
        ))

    for i, url in enumerate(all_urls, start=1):
        try:
            print(f"[PDF] Trying URL source {i}: {url}")
            r = http_get(url, session=session)
            if len(r.content) < 10_000:
                print(f"[WARN] Too small to be PDF: {url}")
                continue
            dest = out_pdf_dir / f"url_{i:02d}_{safe_filename(Path(url.split('?')[0]).name or 'ipc.pdf')}"
            if dest.suffix.lower() != ".pdf":
                dest = dest.with_suffix(".pdf")
            dest.write_bytes(r.content)
            h = sha256_file(dest)
            if h in seen_hashes:
                print(f"[PDF] Skipping duplicate URL PDF: {url}")
                dest.unlink(missing_ok=True)
                continue
            seen_hashes.add(h)
            sources.append(PDFSource(
                source_id=f"url_{i:02d}",
                source_url=r.url or url,
                local_pdf_path=str(dest),
                source_type="url",
                sha256=h,
            ))
        except Exception as e:
            print(f"[WARN] Failed PDF URL: {url}\n       {e}")

    if not sources:
        raise RuntimeError("No valid PDF source found. Provide --pdf_file or --pdf_url.")

    return sources


# ============================================================
# Catalog and chapter parsing
# ============================================================

def parse_chapter_no(line: str) -> str:
    m = re.search(r"\bCHAPTER\s+([IVXLCDM]+[A-Z]?)\b", line, flags=re.I)
    if not m:
        return ""
    return f"CHAPTER {m.group(1).upper()}"


def looks_like_chapter_title(line: str) -> bool:
    """Detect chapter title using canonical IPC chapter-title list plus uppercase fallback."""
    if not line:
        return False
    u = str(line).upper().strip()
    if u.startswith("CHAPTER") or u.startswith("SECTION "):
        return False
    c = canon_heading(line)
    if c in _CANON_CHAPTER_TITLES:
        return True
    if len(str(line).split()) > 18:
        return False
    letters = [ch for ch in str(line) if ch.isalpha()]
    if not letters:
        return False
    upper_ratio = sum(ch.isupper() for ch in letters) / len(letters)
    return upper_ratio > 0.72

def looks_like_subheading(line: str) -> bool:
    """Detect IPC subheadings using full known list from arrangement of sections."""
    if not line:
        return False
    line_clean = clean_for_kb(line)
    u = line_clean.upper()
    if u.startswith("SECTION ") or u.startswith("CHAPTER"):
        return False
    if re.match(r"^\d{1,3}[A-Z]{0,2}\.", line_clean):
        return False
    if len(line_clean.split()) > 24:
        return False
    c = canon_heading(line_clean)
    return c in KNOWN_SUBHEADINGS or c.startswith("of ")

def extract_chapter_mapping_from_text(text: str) -> Dict[str, dict]:
    """Extract web/catalog chapter mapping with known IPC chapter and subheading normalization."""
    raw_lines = [clean_for_kb(x) for x in text.splitlines()]
    lines = [x for x in raw_lines if x]
    section_to_chapter = {}
    current_chapter_no = ""
    current_chapter_title = ""
    current_subheading = ""

    for line in lines:
        chapter_no = parse_chapter_no(line)
        if chapter_no:
            current_chapter_no = chapter_no
            current_chapter_title = normalize_known_chapter_title(chapter_no, "")
            current_subheading = ""
            continue

        if current_chapter_no and looks_like_chapter_title(line):
            current_chapter_title = normalize_known_chapter_title(current_chapter_no, line)
            continue

        if current_chapter_no and looks_like_subheading(line):
            current_subheading = normalize_known_subheading(line)
            continue

        m = re.match(r"^Section\s+(\d{1,3}[A-Z]{0,2})\.\s*(.*?)\.?$", line, flags=re.I)
        if not m:
            m = re.match(r"^(\d{1,3}[A-Z]{0,2})\.\s+(.{3,160})$", line)
        if m:
            sec = normalize_section(m.group(1))
            if not sec:
                continue
            if current_chapter_no or current_chapter_title:
                section_to_chapter[sec] = {
                    "chapter_no": current_chapter_no,
                    "chapter": current_chapter_title,
                    "subheading": current_subheading,
                }
            else:
                fb = fallback_chapter_by_section(sec)
                section_to_chapter[sec] = {
                    "chapter_no": fb.get("chapter_no", ""),
                    "chapter": fb.get("chapter", ""),
                    "subheading": fb.get("subheading", ""),
                }
    return section_to_chapter

def scrape_section_catalog(ipc_page_url: str, cache_html_path: Path, html_file: Optional[str]) -> List[SectionCatalogItem]:
    html, base_url = load_html(ipc_page_url, cache_html_path, html_file)
    soup = BeautifulSoup(html, "lxml")
    page_text = soup.get_text("\n", strip=True)
    section_to_chapter = extract_chapter_mapping_from_text(page_text)

    catalog: List[SectionCatalogItem] = []
    seen = set()
    for a in soup.find_all("a"):
        a_text = clean_for_kb(a.get_text(" ", strip=True))
        m = re.match(r"^Section\s+(\d{1,3}[A-Z]{0,2})\.\s*(.*?)\.?$", a_text, flags=re.I)
        if not m:
            continue
        sec = normalize_section(m.group(1))
        if not sec:
            continue
        title = clean_for_kb(m.group(2)).rstrip(".")
        href = a.get("href") or ""
        section_url = urljoin(base_url, href)
        chapter_info = section_to_chapter.get(sec, {})
        if sec not in seen:
            catalog.append(SectionCatalogItem(
                law="IPC",
                section=sec,
                title=title,
                chapter_no=chapter_info.get("chapter_no", ""),
                chapter=chapter_info.get("chapter", ""),
                subheading=chapter_info.get("subheading", ""),
                section_url=section_url,
                source_url=base_url,
            ))
            seen.add(sec)
    catalog = sorted(catalog, key=lambda x: section_sort_key(x.section))
    print(f"[CATALOG] India Code catalog sections: {len(catalog)}")
    return catalog


# ============================================================
# PDF text parsing
# ============================================================

def extract_pdf_pages(pdf_path: Path) -> List[dict]:
    doc = fitz.open(str(pdf_path))
    pages = []
    for i, page in enumerate(tqdm(doc, desc=f"Reading {pdf_path.name}"), start=1):
        try:
            text = page.get_text("text")
        except Exception:
            text = ""
        pages.append({"page_no": i, "text": text})
    return pages


def build_pdf_text_with_offsets(pages: List[dict]) -> Tuple[str, List[Tuple[int, int, int]]]:
    full_parts = []
    offsets = []
    cursor = 0
    for p in pages:
        page_marker = f"\n\n[[PDF_PAGE_{p['page_no']}]]\n"
        page_text = page_marker + (p.get("text") or "")
        start = cursor
        full_parts.append(page_text)
        cursor += len(page_text)
        offsets.append((start, cursor, p["page_no"]))
    return "".join(full_parts), offsets


def page_for_offset(offsets: List[Tuple[int, int, int]], offset: int) -> int:
    # Linear is ok for small PDFs.
    for start, end, page_no in offsets:
        if start <= offset < end:
            return page_no
    return -1


def normalize_pdf_text_for_headers(text: str) -> str:
    text = text.replace("\r", "\n")
    # Important: do not collapse all line breaks before finding section starts.
    text = text.replace("—", "--").replace("–", "-")
    # Repair line-break inside section header number/title in some PDFs.
    text = re.sub(r"(\n\s*\d{1,3}[A-Z]{0,2})\s*\n\s*\.\s*", r"\1. ", text)
    return text


def remove_pdf_noise(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\[\[PDF_PAGE_\d+\]\]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def find_actual_body_start(full_text: str) -> int:
    # Prefer later occurrence after arrangement of sections.
    patterns = [
        r"\b1\.\s*Title\s+and\s+extent\s+of\s+operation\s+of\s+the\s+Code",
        r"\b1\.\s*Title\s+and\s+extent",
        r"\bTHE\s+INDIAN\s+PENAL\s+CODE\b",
    ]
    for pat in patterns:
        matches = list(re.finditer(pat, full_text, flags=re.I))
        if len(matches) >= 2:
            return matches[1].start()
        if len(matches) == 1 and pat != patterns[-1]:
            return matches[0].start()
    matches = list(re.finditer(patterns[-1], full_text, flags=re.I))
    if matches:
        return matches[-1].start() if len(matches) > 1 else matches[0].start()
    return 0


def compile_header_regex(section: str, title: str = "") -> re.Pattern:
    sec = re.escape(section)
    title = clean_for_kb(title)
    # Allow footnote markers before section, and bracketed or superscript-like noise.
    sec_prefix = rf"(?:^|\n)\s*(?:\^?\d+\s*)?(?:\[\s*)?{sec}\s*(?:\])?\.\s*"

    words = re.findall(r"[A-Za-z0-9']+", title)
    if words:
        # first 3 words are enough; some PDFs have punctuation/footnotes in title.
        title_part = r"\W+".join(re.escape(w) for w in words[:3])
        return re.compile(sec_prefix + title_part, flags=re.I | re.M)
    return re.compile(sec_prefix, flags=re.I | re.M)


def generic_section_start_regex() -> re.Pattern:
    # Must be at a new line; rejects illustrations (a), page numbers, years.
    # Captures IPC section variants like 120A, 153AA, 498A.
    return re.compile(
        r"(?im)(?:^|\n)\s*(?:\^?\d+\s*)?(?:\[\s*)?(\d{1,3}[A-Z]{0,2})\s*(?:\])?\.\s+([A-Z][^\n]{2,220})"
    )


def find_section_starts(
    full_text: str,
    offsets: List[Tuple[int, int, int]],
    catalog: List[SectionCatalogItem],
) -> Dict[str, dict]:
    full_text = normalize_pdf_text_for_headers(full_text)
    body_start = find_actual_body_start(full_text)
    searchable = full_text[body_start:]
    starts: Dict[str, dict] = {}

    # 1) Try catalog title-based search.
    for item in catalog:
        regex = compile_header_regex(item.section, item.title)
        matches = list(regex.finditer(searchable))
        if not matches:
            regex = compile_header_regex(item.section, "")
            matches = list(regex.finditer(searchable))
        if matches:
            abs_start = body_start + matches[0].start()
            starts[item.section] = {
                "start": abs_start,
                "page_no": page_for_offset(offsets, abs_start),
                "method": "catalog",
                "title_hint": item.title,
            }

    # 2) Add generic detected sections not found by catalog.
    # This helps if India Code catalog missed repealed/inserted sections.
    for m in generic_section_start_regex().finditer(searchable):
        sec = normalize_section(m.group(1))
        if not sec:
            continue
        # Avoid obvious TOC fragments by requiring body start and plausible title.
        title_hint = clean_for_kb(m.group(2))
        if len(title_hint.split()) > 25:
            continue
        abs_start = body_start + m.start()
        if sec not in starts:
            starts[sec] = {
                "start": abs_start,
                "page_no": page_for_offset(offsets, abs_start),
                "method": "generic",
                "title_hint": title_hint,
            }

    return starts


def extract_illustrations(section_text: str) -> Tuple[bool, str]:
    """
    Extract illustration block. Boundaries are tricky.
    We keep only from Illustration(s) marker to end of the current section text,
    but cut off common trailing editorial/footer fragments.
    """
    text = clean_space(section_text)
    m = re.search(r"\bIllustrations?\b\s*\.?\s*:?", text, flags=re.I)
    if not m:
        return False, ""

    block = text[m.start():].strip()

    # Cut common PDF/source footer lines when present.
    cut_patterns = [
        r"\n\s*COMMENTS\b",
        r"\n\s*STATE\s+AMENDMENTS\b",
        r"\n\s*Explanation\s+to\s+section\b",  # rare defensive cut only if a new heading appears
        r"\n\s*CHAPTER\s+[IVXLCDM]+\b",
    ]
    cut_at = len(block)
    for pat in cut_patterns:
        mm = re.search(pat, block, flags=re.I)
        if mm:
            cut_at = min(cut_at, mm.start())
    block = block[:cut_at].strip()
    return True, block


def candidate_quality_score(section: str, raw_text: str, title_hint: str) -> Tuple[float, str]:
    clean = clean_for_kb(raw_text)
    words = clean.split()
    word_count = len(words)
    notes = []

    score = 0.0
    if clean:
        score += 20
    if re.match(rf"^\s*(?:\^?\d+\s*)?(?:\[\s*)?{re.escape(section)}\s*(?:\])?\.", raw_text.strip(), flags=re.I):
        score += 15
    if title_hint:
        title_words = [w.lower() for w in re.findall(r"[A-Za-z0-9']+", title_hint)[:3]]
        lower = clean.lower()
        if title_words and all(w in lower[:400] for w in title_words):
            score += 15
        else:
            notes.append("title words not confirmed near start")

    if 8 <= word_count <= 1800:
        score += 25
    elif word_count < 8:
        score -= 40
        notes.append(f"short_text:{word_count}")
    elif word_count > 2500:
        score -= 25
        notes.append(f"very_long:{word_count}")
    else:
        score += 10

    # If section text contains several later section headers, boundary is bad.
    later_headers = list(generic_section_start_regex().finditer("\n" + raw_text))
    if len(later_headers) >= 2:
        score -= 20 * (len(later_headers) - 1)
        notes.append(f"possible_boundary_leak:{len(later_headers)}_headers")

    has_illus, _ = extract_illustrations(raw_text)
    if has_illus:
        score += 5

    upper = clean.upper()
    if "REPEALED" in upper or "OMITTED" in upper:
        score += 10
        notes.append("repealed_or_omitted")

    return score, "; ".join(notes)


def extract_sections_from_single_pdf(source: PDFSource, catalog: List[SectionCatalogItem], out_source_dir: Path) -> Dict[str, SectionCandidate]:
    pdf_path = Path(source.local_pdf_path)
    pages = extract_pdf_pages(pdf_path)
    full_text, offsets = build_pdf_text_with_offsets(pages)
    full_text = normalize_pdf_text_for_headers(full_text)

    save_text(full_text, out_source_dir / f"{source.source_id}_text_with_page_markers.txt")

    starts = find_section_starts(full_text, offsets, catalog)
    ordered = sorted(
        [(sec, info["start"], info.get("page_no", -1), info.get("title_hint", ""), info.get("method", ""))
         for sec, info in starts.items()],
        key=lambda x: x[1]
    )

    results: Dict[str, SectionCandidate] = {}
    for i, (sec, start, page_no, title_hint, method) in enumerate(ordered):
        end = ordered[i + 1][1] if i + 1 < len(ordered) else len(full_text)
        raw = full_text[start:end]
        raw = remove_pdf_noise(raw)
        clean = clean_for_kb(raw)
        has_illus, illus = extract_illustrations(raw)
        score, notes = candidate_quality_score(sec, raw, title_hint)
        if method:
            notes = (notes + "; " if notes else "") + f"start_method:{method}"

        results[sec] = SectionCandidate(
            section=sec,
            title_hint=title_hint,
            raw_text=raw,
            clean_text=clean,
            source_page=str(page_no) if page_no != -1 else "",
            source_url=source.source_url,
            source_id=source.source_id,
            word_count=len(clean.split()),
            has_illustration=has_illus,
            illustrations=illus,
            candidate_score=score,
            candidate_notes=notes,
        )

    print(f"[EXTRACT] {source.source_id}: extracted {len(results)} candidate sections from {pdf_path.name}")
    return results


def build_catalog_from_pdfs_if_needed(
    catalog: List[SectionCatalogItem],
    all_candidates: Dict[str, List[SectionCandidate]],
    ipc_page_url: str,
) -> List[SectionCatalogItem]:
    existing = {c.section for c in catalog}
    additions = []
    for sec, cands in all_candidates.items():
        if sec in existing:
            continue
        best = max(cands, key=lambda c: c.candidate_score)
        title = best.title_hint
        # Fallback title from first line after section number.
        if not title:
            first = clean_for_kb(best.raw_text[:400])
            m = re.match(rf"{re.escape(sec)}\.\s+(.+?)(?:--|—|\.\s|$)", first)
            title = clean_for_kb(m.group(1)) if m else ""
        additions.append(SectionCatalogItem(
            law="IPC",
            section=sec,
            title=title,
            chapter_no="",
            chapter="",
            subheading="",
            section_url="",
            source_url=ipc_page_url,
        ))
    if additions:
        print(f"[CATALOG] Added {len(additions)} PDF-only sections missing from HTML catalog")
    return sorted(catalog + additions, key=lambda x: section_sort_key(x.section))




# ============================================================
# PDF-based chapter mapping and visualization
# ============================================================

_ROMAN_VALUES = {
    "I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000
}


def roman_to_int(value: str) -> int:
    value = str(value).upper().strip()
    total = 0
    prev = 0
    for ch in reversed(value):
        v = _ROMAN_VALUES.get(ch, 0)
        if v < prev:
            total -= v
        else:
            total += v
            prev = v
    return total


def line_offsets(text: str):
    """Yield (line, start_offset, end_offset)."""
    pos = 0
    for line in text.splitlines(keepends=True):
        start = pos
        end = pos + len(line)
        pos = end
        yield line.rstrip("\r\n"), start, end


def looks_like_pdf_chapter_title(line: str) -> bool:
    line = clean_for_kb(line)
    if not line:
        return False
    upper = line.upper()
    if upper.startswith("CHAPTER") or upper.startswith("SECTION"):
        return False
    if re.match(r"^\d{1,3}[A-Z]{0,2}\.", line):
        return False
    c = canon_heading(line)
    if c in _CANON_CHAPTER_TITLES:
        return True
    if len(line.split()) > 18:
        return False
    letters = [ch for ch in line if ch.isalpha()]
    if not letters:
        return False
    upper_ratio = sum(ch.isupper() for ch in letters) / len(letters)
    return upper_ratio >= 0.65

def looks_like_pdf_subheading(line: str) -> bool:
    line = clean_for_kb(line)
    if not line:
        return False
    upper = line.upper()
    if upper.startswith("CHAPTER") or upper.startswith("SECTION"):
        return False
    if re.match(r"^\d{1,3}[A-Z]{0,2}\.", line):
        return False
    if len(line.split()) > 24:
        return False
    c = canon_heading(line)
    return c in KNOWN_SUBHEADINGS or c.startswith("of ")

def pdf_section_line_match(line: str):
    """Return (section, title) from a body section heading line, or None."""
    line = clean_for_kb(line)
    if not line:
        return None
    # Handles: 302. Punishment for murder.--Whoever...
    # Also handles footnote number before section: 1 375. Rape.--...
    m = re.match(
        r"^(?:\^?\d+\s+)?(?:\[\s*)?(\d{1,3}[A-Z]{0,2})(?:\s*\])?\.\s+(.{3,220})$",
        line,
        flags=re.I,
    )
    if not m:
        return None
    sec = normalize_section(m.group(1))
    if not sec:
        return None
    title = clean_for_kb(m.group(2))
    # Cut body continuation from title.
    title = re.split(r"\s*(?:--|—|–)\s*", title)[0]
    title = re.split(r"\.\s+", title)[0]
    title = title.strip(" .:-")
    # Reject obvious page/footer noise.
    if len(title.split()) > 24:
        title = " ".join(title.split()[:24])
    return sec, title


def extract_pdf_body_chapter_map(full_text: str, offsets: List[Tuple[int, int, int]], source: PDFSource) -> Tuple[Dict[str, dict], List[dict]]:
    """
    Extract section -> chapter mapping directly from the Act body in a PDF.

    This is the important fix: it does not depend on the saved India Code HTML tree.
    It reads body order like:
        CHAPTER XVI
        OF OFFENCES AFFECTING THE HUMAN BODY
        Of offences affecting life
        299. Culpable homicide.--...
    """
    text = normalize_pdf_text_for_headers(full_text)
    body_start = find_actual_body_start(text)

    current_chapter_no = ""
    current_chapter = ""
    current_subheading = ""
    seen_chapter_after_body = False
    section_map: Dict[str, dict] = {}
    outline_rows: List[dict] = []

    lines = list(line_offsets(text))
    for line, start, end in lines:
        if end < body_start:
            continue
        clean_line = clean_for_kb(line)
        if not clean_line:
            continue
        clean_line = re.sub(r"\[\[PDF_PAGE_\d+\]\]", "", clean_line).strip()
        if not clean_line:
            continue

        ch = parse_chapter_no(clean_line)
        if ch:
            current_chapter_no = ch
            current_chapter = ""
            current_subheading = ""
            seen_chapter_after_body = True
            outline_rows.append({
                "source_id": source.source_id,
                "source_url": source.source_url,
                "event": "chapter",
                "chapter_no": current_chapter_no,
                "chapter": "",
                "subheading": "",
                "section": "",
                "title": "",
                "page": page_for_offset(offsets, start),
                "offset": start,
            })
            continue

        if current_chapter_no and not current_chapter and looks_like_pdf_chapter_title(clean_line):
            current_chapter = normalize_known_chapter_title(current_chapter_no, clean_line)
            if outline_rows and outline_rows[-1]["event"] == "chapter" and not outline_rows[-1]["chapter"]:
                outline_rows[-1]["chapter"] = current_chapter
            continue

        # Subheading is allowed only after a chapter title has been established.
        if current_chapter_no and current_chapter and looks_like_pdf_subheading(clean_line):
            current_subheading = normalize_known_subheading(clean_line)
            outline_rows.append({
                "source_id": source.source_id,
                "source_url": source.source_url,
                "event": "subheading",
                "chapter_no": current_chapter_no,
                "chapter": current_chapter,
                "subheading": current_subheading,
                "section": "",
                "title": "",
                "page": page_for_offset(offsets, start),
                "offset": start,
            })
            continue

        sm = pdf_section_line_match(clean_line)
        if sm and current_chapter_no:
            sec, title = sm
            if sec not in section_map:
                section_map[sec] = {
                    "chapter_no": current_chapter_no,
                    "chapter": current_chapter,
                    "subheading": current_subheading,
                    "chapter_source": f"pdf_body:{source.source_id}",
                    "chapter_page": str(page_for_offset(offsets, start)),
                    "chapter_confidence": "high" if seen_chapter_after_body and current_chapter else "medium",
                    "pdf_title": title,
                }
            outline_rows.append({
                "source_id": source.source_id,
                "source_url": source.source_url,
                "event": "section",
                "chapter_no": current_chapter_no,
                "chapter": current_chapter,
                "subheading": current_subheading,
                "section": sec,
                "title": title,
                "page": page_for_offset(offsets, start),
                "offset": start,
            })

    return section_map, outline_rows


def extract_pdf_chapter_map_from_source(source: PDFSource, out_source_dir: Path) -> Tuple[Dict[str, dict], List[dict]]:
    pdf_path = Path(source.local_pdf_path)
    pages = extract_pdf_pages(pdf_path)
    full_text, offsets = build_pdf_text_with_offsets(pages)
    chapter_map, outline_rows = extract_pdf_body_chapter_map(full_text, offsets, source)
    pd.DataFrame(outline_rows).to_csv(out_source_dir / f"{source.source_id}_chapter_outline.csv", index=False)
    print(f"[CHAPTER] {source.source_id}: mapped {len(chapter_map)} sections to chapters from PDF body")
    return chapter_map, outline_rows


def choose_consensus_chapter_map(
    catalog: List[SectionCatalogItem],
    pdf_chapter_maps: Dict[str, List[dict]],
) -> Tuple[Dict[str, dict], List[dict]]:
    """Choose chapter info by PDF consensus, then HTML, then deterministic IPC section-range fallback."""
    html_by_sec = {c.section: c for c in catalog}
    all_sections = sorted(set(html_by_sec) | set(pdf_chapter_maps), key=section_sort_key)
    selected: Dict[str, dict] = {}
    diagnostics: List[dict] = []

    for sec in all_sections:
        pdf_items = pdf_chapter_maps.get(sec, [])
        html_item = html_by_sec.get(sec)

        vote_counter = Counter()
        for item in pdf_items:
            chapter_no_i = item.get("chapter_no", "")
            chapter_i = normalize_known_chapter_title(chapter_no_i, item.get("chapter", "")) if chapter_no_i else item.get("chapter", "")
            sub_i = normalize_known_subheading(item.get("subheading", "")) if item.get("subheading", "") else ""
            key = (chapter_no_i, chapter_i, sub_i)
            if key[0] or key[1]:
                vote_counter[key] += 1

        if vote_counter:
            (chapter_no, chapter, subheading), count = vote_counter.most_common(1)[0]
            chosen_sources = []
            for x in pdf_items:
                ch_no_x = x.get("chapter_no", "")
                ch_x = normalize_known_chapter_title(ch_no_x, x.get("chapter", "")) if ch_no_x else x.get("chapter", "")
                sub_x = normalize_known_subheading(x.get("subheading", "")) if x.get("subheading", "") else ""
                if (ch_no_x, ch_x, sub_x) == (chapter_no, chapter, subheading):
                    chosen_sources.append(x.get("chapter_source", ""))
            confidence = "high" if count >= 2 else "medium"
            source = ",".join(chosen_sources)
            notes = "chapter selected from PDF body order"
        elif html_item and (html_item.chapter_no or html_item.chapter):
            chapter_no = html_item.chapter_no
            chapter = normalize_known_chapter_title(chapter_no, html_item.chapter) if chapter_no else html_item.chapter
            subheading = normalize_known_subheading(html_item.subheading) if html_item.subheading else ""
            confidence = "low"
            source = "html_fallback"
            notes = "PDF chapter mapping unavailable; used HTML fallback"
        else:
            fb = fallback_chapter_by_section(sec)
            chapter_no = fb.get("chapter_no", "")
            chapter = fb.get("chapter", "")
            subheading = fb.get("subheading", "")
            confidence = "range_fallback" if chapter_no else "missing"
            source = fb.get("chapter_source", "missing")
            notes = "PDF/HTML chapter mapping unavailable; used deterministic IPC section-range fallback" if chapter_no else "No PDF, HTML, or range chapter mapping"

        html_chapter_no = html_item.chapter_no if html_item else ""
        html_chapter = html_item.chapter if html_item else ""
        mismatch = bool(html_chapter_no and chapter_no and html_chapter_no != chapter_no)
        if mismatch:
            notes += f"; HTML chapter mismatch: {html_chapter_no} vs selected {chapter_no}"

        selected[sec] = {
            "chapter_no": chapter_no,
            "chapter": chapter,
            "subheading": subheading,
            "chapter_source": source,
            "chapter_confidence": confidence,
            "chapter_notes": notes,
        }
        diagnostics.append({
            "section": sec,
            "selected_chapter_no": chapter_no,
            "selected_chapter": chapter,
            "selected_subheading": subheading,
            "selected_source": source,
            "confidence": confidence,
            "notes": notes,
            "html_chapter_no": html_chapter_no,
            "html_chapter": html_chapter,
            "pdf_candidate_count": len(pdf_items),
            "pdf_candidates_json": json.dumps(pdf_items, ensure_ascii=False),
        })

    return selected, diagnostics

def apply_chapter_map_to_catalog(catalog: List[SectionCatalogItem], chapter_map: Dict[str, dict]) -> List[SectionCatalogItem]:
    fixed = []
    for item in catalog:
        cm = chapter_map.get(item.section, {})
        fixed.append(SectionCatalogItem(
            law=item.law,
            section=item.section,
            title=item.title,
            chapter_no=cm.get("chapter_no", item.chapter_no),
            chapter=cm.get("chapter", item.chapter),
            subheading=cm.get("subheading", item.subheading),
            section_url=item.section_url,
            source_url=item.source_url,
        ))
    return sorted(fixed, key=lambda x: section_sort_key(x.section))


def save_chapter_visualization(rows: List[IPCSectionRow], out_dir: Path):
    """Create human-readable chapter-wise HTML page."""
    ensure_dir(out_dir)
    df = pd.DataFrame([asdict(r) for r in rows])
    if df.empty:
        return
    df["section_sort_num"] = df["section"].astype(str).str.extract(r"(\d+)")[0].fillna("9999").astype(int)
    df = df.sort_values(["chapter_no", "section_sort_num", "section"])

    css = """
    <style>
    body { font-family: Arial, sans-serif; margin: 24px; background: #fafafa; color: #222; }
    h1 { margin-bottom: 4px; }
    h2 { background: #222; color: white; padding: 10px; border-radius: 6px; }
    h3 { color: #444; margin-top: 20px; }
    table { border-collapse: collapse; width: 100%; margin-bottom: 28px; background: white; }
    th, td { border: 1px solid #ddd; padding: 8px; vertical-align: top; font-size: 13px; }
    th { background: #f0f0f0; position: sticky; top: 0; }
    .ok { background: #e8f6ec; }
    .needs_check { background: #fff4e5; }
    .short_text { background: #ffecec; }
    .duplicate { background: #e9ecff; }
    .sec { font-weight: bold; white-space: nowrap; }
    .small { color: #666; font-size: 12px; }
    details summary { cursor: pointer; color: #0645ad; }
    </style>
    """
    html = ["<html><head><meta charset='utf-8'>", css, "</head><body>"]
    html.append("<h1>IPC Chapter-wise Section Visualization</h1>")
    html.append("<p class='small'>Generated from PDF-based chapter mapping. Use this to manually verify chapter/section alignment.</p>")

    for (chapter_no, chapter), g in df.groupby(["chapter_no", "chapter"], dropna=False):
        html.append(f"<h2>{chapter_no or 'NO CHAPTER'} — {chapter or 'Missing chapter title'}</h2>")
        subgroups = g.groupby("subheading", dropna=False)
        for subheading, sg in subgroups:
            if str(subheading).strip() and str(subheading) != "nan":
                html.append(f"<h3>{subheading}</h3>")
            html.append("<table><tr><th>Section</th><th>Title</th><th>Quality</th><th>Page</th><th>Chapter source</th><th>Text preview</th></tr>")
            for _, r in sg.iterrows():
                q = str(r.get("quality_flag", ""))
                preview = str(r.get("clean_text", ""))[:700].replace("<", "&lt;").replace(">", "&gt;")
                full = str(r.get("clean_text", "")).replace("<", "&lt;").replace(">", "&gt;")
                html.append(
                    f"<tr class='{q}'>"
                    f"<td class='sec'>{r.get('section','')}</td>"
                    f"<td>{r.get('title','')}</td>"
                    f"<td>{q}<br><span class='small'>{r.get('notes','')}</span></td>"
                    f"<td>{r.get('source_page','')}</td>"
                    f"<td><span class='small'>{r.get('chapter_source','')}<br>{r.get('chapter_confidence','')}<br>{r.get('chapter_notes','')}</span></td>"
                    f"<td>{preview}<details><summary>full text</summary><div>{full}</div></details></td>"
                    f"</tr>"
                )
            html.append("</table>")
    html.append("</body></html>")
    (out_dir / "ipc_chapter_visualization.html").write_text("\n".join(html), encoding="utf-8")


# ============================================================
# Chapter correction / validation
# ============================================================

def fill_missing_chapters_by_nearest(catalog: List[SectionCatalogItem]) -> List[SectionCatalogItem]:
    """
    If saved/bypassed HTML caused some sections to lose chapter mapping, fill by nearest previous known section.
    This is a practical fallback; rows still get needs_check_chapter note if originally missing.
    """
    catalog = sorted(catalog, key=lambda x: section_sort_key(x.section))
    last_chapter_no = ""
    last_chapter = ""
    last_subheading = ""

    fixed = []
    for item in catalog:
        chapter_no = item.chapter_no or last_chapter_no
        chapter = item.chapter or last_chapter
        subheading = item.subheading or last_subheading
        if item.chapter_no:
            last_chapter_no = item.chapter_no
        if item.chapter:
            last_chapter = item.chapter
        if item.subheading:
            last_subheading = item.subheading
        fixed.append(SectionCatalogItem(
            law=item.law,
            section=item.section,
            title=item.title,
            chapter_no=chapter_no,
            chapter=chapter,
            subheading=subheading,
            section_url=item.section_url,
            source_url=item.source_url,
        ))
    return fixed


# ============================================================
# Merge and final rows
# ============================================================

def assign_quality_flag(best: Optional[SectionCandidate], duplicate: bool, original_missing_chapter: bool) -> Tuple[str, str]:
    """Quality flag is only for section text extraction. Chapter fallback is noted but not a failure."""
    notes = []
    if duplicate:
        notes.append("duplicate section in catalog")
    if original_missing_chapter:
        notes.append("chapter metadata filled or verified by PDF/range fallback")

    if best is None:
        notes.append("not found in any PDF source")
        return "needs_check", "; ".join(notes)

    if best.candidate_notes:
        notes.append(best.candidate_notes)

    wc = best.word_count
    upper = best.clean_text.upper()
    is_repealed_or_omitted = "REPEALED" in upper or "OMITTED" in upper

    if not best.clean_text:
        notes.append("empty extracted text")
        return "needs_check", "; ".join(notes)
    if wc < 8 and not is_repealed_or_omitted:
        notes.append(f"very short text: {wc} words")
        return "short_text", "; ".join(notes)
    if wc > 2500:
        notes.append(f"very long text: {wc} words; check boundary")
        return "needs_check", "; ".join(notes)
    if duplicate:
        return "duplicate", "; ".join(notes)
    if best.candidate_score < 25:
        notes.append(f"low candidate score: {best.candidate_score:.1f}")
        return "needs_check", "; ".join(notes)
    return "ok", "; ".join(notes)

def merge_candidates(
    catalog: List[SectionCatalogItem],
    all_candidates: Dict[str, List[SectionCandidate]],
    original_missing_chapters: set,
    selected_chapter_map: Optional[Dict[str, dict]] = None,
) -> List[IPCSectionRow]:
    section_counts = Counter([x.section for x in catalog])
    rows: List[IPCSectionRow] = []

    for item in sorted(catalog, key=lambda x: section_sort_key(x.section)):
        cands = all_candidates.get(item.section, [])
        cands_sorted = sorted(cands, key=lambda c: c.candidate_score, reverse=True)
        best = cands_sorted[0] if cands_sorted else None
        duplicate = section_counts[item.section] > 1
        original_missing_chapter = item.section in original_missing_chapters
        quality_flag, notes = assign_quality_flag(best, duplicate, original_missing_chapter)

        alt_json = json.dumps([
            {
                "source_id": c.source_id,
                "source_url": c.source_url,
                "source_page": c.source_page,
                "word_count": c.word_count,
                "has_illustration": c.has_illustration,
                "candidate_score": round(c.candidate_score, 2),
                "candidate_notes": c.candidate_notes,
            }
            for c in cands_sorted
        ], ensure_ascii=False)

        cm = (selected_chapter_map or {}).get(item.section, {})
        rows.append(IPCSectionRow(
            law="IPC",
            section=item.section,
            title=item.title or (best.title_hint if best else ""),
            chapter=cm.get("chapter", item.chapter),
            chapter_no=cm.get("chapter_no", item.chapter_no),
            subheading=cm.get("subheading", item.subheading),
            raw_text=best.raw_text if best else "",
            clean_text=best.clean_text if best else "",
            has_illustration=best.has_illustration if best else False,
            illustrations=best.illustrations if best else "",
            source_page=best.source_page if best else "",
            source_url=best.source_url if best else "",
            section_url=item.section_url,
            quality_flag=quality_flag,
            notes=notes,
            merged_from_sources=",".join(c.source_id for c in cands_sorted),
            alternative_sources_json=alt_json,
            chapter_source=cm.get("chapter_source", "html_or_previous_fallback"),
            chapter_confidence=cm.get("chapter_confidence", "low"),
            chapter_notes=cm.get("chapter_notes", ""),
        ))
    return rows


# ============================================================
# Save outputs / reports
# ============================================================

def save_outputs(rows: List[IPCSectionRow], all_candidates: Dict[str, List[SectionCandidate]], pdf_sources: List[PDFSource], out_dir: Path):
    ensure_dir(out_dir)
    dict_rows = [asdict(r) for r in rows]

    pd.DataFrame(dict_rows).to_csv(out_dir / "ipc_master.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    save_jsonl(dict_rows, out_dir / "ipc_master.jsonl")

    illustration_rows = [
        {
            "law": r.law,
            "section": r.section,
            "title": r.title,
            "chapter_no": r.chapter_no,
            "chapter": r.chapter,
            "subheading": r.subheading,
            "source_page": r.source_page,
            "source_url": r.source_url,
            "section_url": r.section_url,
            "illustrations": r.illustrations,
            "quality_flag": r.quality_flag,
        }
        for r in rows if r.has_illustration
    ]
    pd.DataFrame(illustration_rows).to_csv(out_dir / "ipc_illustrations.csv", index=False, quoting=csv.QUOTE_MINIMAL)

    # Candidate detail table for debugging which source performed better.
    cand_rows = []
    for sec, cands in all_candidates.items():
        for c in cands:
            cand_rows.append(asdict(c))
    pd.DataFrame(cand_rows).to_csv(out_dir / "ipc_all_pdf_candidates.csv", index=False, quoting=csv.QUOTE_MINIMAL)

    pd.DataFrame([asdict(s) for s in pdf_sources]).to_csv(out_dir / "ipc_pdf_sources_used.csv", index=False)

    quality_counter = Counter(r.quality_flag for r in rows)
    report = {
        "total_sections_final": len(rows),
        "sections_with_illustrations": len(illustration_rows),
        "quality_counts": dict(quality_counter),
        "pdf_sources_used": [asdict(s) for s in pdf_sources],
        "missing_or_check_sections": [
            {
                "section": r.section,
                "title": r.title,
                "chapter_no": r.chapter_no,
                "chapter": r.chapter,
                "quality_flag": r.quality_flag,
                "notes": r.notes,
                "source_url": r.source_url,
                "source_page": r.source_page,
            }
            for r in rows if r.quality_flag != "ok"
        ],
    }
    (out_dir / "ipc_scrape_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n[SAVED]")
    for name in [
        "ipc_master.csv",
        "ipc_master.jsonl",
        "ipc_illustrations.csv",
        "ipc_all_pdf_candidates.csv",
        "ipc_pdf_sources_used.csv",
        "ipc_scrape_report.json",
    ]:
        print(out_dir / name)

    print("\n[REPORT]")
    print(json.dumps({
        "total_sections_final": report["total_sections_final"],
        "sections_with_illustrations": report["sections_with_illustrations"],
        "quality_counts": report["quality_counts"],
        "num_pdf_sources": len(pdf_sources),
    }, ensure_ascii=False, indent=2))


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Multi-source IPC section-wise scraper from India Code HTML + multiple PDFs.")
    parser.add_argument("--ipc_page_url", type=str, default=DEFAULT_IPC_PAGE_URL)
    parser.add_argument("--html_file", type=str, default=None, help="Saved India Code HTML file. Recommended if India Code blocks requests.")
    parser.add_argument("--pdf_url", action="append", default=[], help="Repeatable: official PDF URL source.")
    parser.add_argument("--pdf_file", action="append", default=[], help="Repeatable: local PDF source.")
    parser.add_argument("--use_default_pdf_urls", action="store_true", help="Also try built-in official/default IPC PDF URLs.")
    parser.add_argument("--out_dir", type=str, default="data/statutes/ipc_multisource")

    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    source_dir = out_dir / "source"
    pdf_dir = source_dir / "pdfs"
    ensure_dir(source_dir)

    html_cache = source_dir / "ipc_indiacode_page.html"

    # 1. Catalog from saved HTML. Use it mainly for section URLs and title hints.
    # Chapter mapping will be corrected from PDF body order below.
    catalog = scrape_section_catalog(args.ipc_page_url, html_cache, args.html_file)
    original_missing_chapters = {c.section for c in catalog if not c.chapter_no or not c.chapter}

    # 2. PDF source preparation
    use_defaults = args.use_default_pdf_urls or (not args.pdf_url and not args.pdf_file)
    pdf_sources = prepare_pdf_sources(args.pdf_url, args.pdf_file, pdf_dir, use_default_urls=use_defaults)

    # 3. Extract each source separately: PDF chapter maps + section text candidates.
    all_candidates: Dict[str, List[SectionCandidate]] = defaultdict(list)
    pdf_chapter_maps: Dict[str, List[dict]] = defaultdict(list)
    all_chapter_outline_rows: List[dict] = []
    per_source_dir = source_dir / "per_source_text"
    ensure_dir(per_source_dir)

    for src in pdf_sources:
        try:
            chapter_map, outline_rows = extract_pdf_chapter_map_from_source(src, per_source_dir)
            for sec, info in chapter_map.items():
                pdf_chapter_maps[sec].append(info)
            all_chapter_outline_rows.extend(outline_rows)
        except Exception as e:
            print(f"[WARN] PDF chapter mapping failed for {src.source_id}: {src.source_url}\n       {e}")

        try:
            cands = extract_sections_from_single_pdf(src, catalog, per_source_dir)
            for sec, cand in cands.items():
                all_candidates[sec].append(cand)
        except Exception as e:
            print(f"[WARN] Extraction failed for {src.source_id}: {src.source_url}\n       {e}")

    # 4. Add PDF-only sections to catalog if the saved HTML/catalog is incomplete.
    catalog = build_catalog_from_pdfs_if_needed(catalog, all_candidates, args.ipc_page_url)
    original_missing_chapters.update({c.section for c in catalog if not c.chapter_no or not c.chapter})

    # 5. Select section -> chapter mapping by PDF consensus, then apply it to the catalog.
    selected_chapter_map, chapter_diagnostics = choose_consensus_chapter_map(catalog, pdf_chapter_maps)
    ensure_dir(out_dir)
    pd.DataFrame(chapter_diagnostics).to_csv(out_dir / "ipc_chapter_alignment.csv", index=False)
    pd.DataFrame(all_chapter_outline_rows).to_csv(out_dir / "ipc_pdf_chapter_outline_all_sources.csv", index=False)
    catalog = apply_chapter_map_to_catalog(catalog, selected_chapter_map)

    # Preserve missing flags after PDF consensus.
    original_missing_chapters.update({sec for sec, info in selected_chapter_map.items() if not info.get("chapter_no") or not info.get("chapter")})

    # 6. Merge best section text candidates from all sources.
    rows = merge_candidates(catalog, all_candidates, original_missing_chapters, selected_chapter_map=selected_chapter_map)

    # 7. Save outputs + visualization.
    save_outputs(rows, all_candidates, pdf_sources, out_dir)
    save_chapter_visualization(rows, out_dir)
    print(out_dir / "ipc_chapter_alignment.csv")
    print(out_dir / "ipc_pdf_chapter_outline_all_sources.csv")
    print(out_dir / "ipc_chapter_visualization.html")



if __name__ == "__main__":
    main()
