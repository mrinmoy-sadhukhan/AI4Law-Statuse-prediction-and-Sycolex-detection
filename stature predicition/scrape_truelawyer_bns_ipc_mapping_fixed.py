"""
Scrape BNS -> IPC cross-reference mapping from TrueLawyer BNS pages.

Target source:
  https://truelawyer.in/bharatiya-nyaya-sanhita
  https://truelawyer.in/bharatiya-nyaya-sanhita/section-<N>

Outputs:
  - truelawyer_bns_to_ipc_mapping.csv
  - truelawyer_ipc_to_bns_mapping.csv
  - truelawyer_bns_ipc_mapping_raw.jsonl
  - truelawyer_scrape_report.json

Important:
  TrueLawyer is a private legal website, not an official government source.
  Use this mapping as a secondary/cross-reference source and verify against official/government comparative PDFs.
"""

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry


BASE_URL = "https://truelawyer.in"
DEFAULT_INDEX_URL = "https://truelawyer.in/bharatiya-nyaya-sanhita"
DEFAULT_SECTION_URL_TEMPLATE = "https://truelawyer.in/bharatiya-nyaya-sanhita/section-{section}"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
}


@dataclass
class MappingRow:
    bns_section: str
    bns_title: str
    ipc_sections: str
    ipc_section_list: List[str]
    relation: str
    mapping_type: str
    note: str
    source_url: str
    source_type: str
    quality_flag: str
    raw_cross_reference_text: str


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clean_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text)
    text = text.replace("\x00", " ").replace("\x0c", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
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


def http_get(url: str, session: Optional[requests.Session] = None, timeout: int = 45) -> requests.Response:
    if session is None:
        session = build_session()
    r = session.get(url, timeout=timeout, allow_redirects=True)
    r.raise_for_status()
    return r


def save_jsonl(rows: List[dict], path: Path) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            json.dump(row, f, ensure_ascii=False, default=str)
            f.write("\n")


def normalize_bns_section(value: str) -> str:
    """
    BNS examples:
      318 -> 318
      3(5) -> 3(5)
      Section 106 (1) -> 106(1)
    """
    if value is None:
        return ""
    s = str(value).upper().strip()
    s = s.replace("BNS", "")
    s = s.replace("BHARATIYA NYAYA SANHITA", "")
    s = s.replace("SECTION", "")
    s = s.replace("SEC.", "")
    s = s.replace("SEC", "")
    s = s.replace(" ", "")
    s = s.replace("-", "")
    m = re.search(r"(\d{1,3}(?:\([0-9A-Z]+\))?[A-Z]?)", s)
    if not m:
        return ""
    return m.group(1)


def normalize_ipc_section(value: str) -> str:
    """
    IPC examples:
      302 -> 302
      498-A -> 498A
      376B -> 376B
      Section 304 A -> 304A
    """
    if value is None:
        return ""
    s = str(value).upper().strip()
    s = s.replace("IPC", "")
    s = s.replace("INDIAN PENAL CODE", "")
    s = s.replace("SECTION", "")
    s = s.replace("SEC.", "")
    s = s.replace("SEC", "")
    s = s.replace(" ", "")
    s = s.replace("-", "")
    m = re.search(r"(\d{1,3}[A-Z]{0,2})", s)
    if not m:
        return ""
    out = m.group(1)
    try:
        n = int(re.match(r"\d+", out).group())
        if n < 1 or n > 511:
            return ""
    except Exception:
        return ""
    return out


def split_ipc_sections(text: str) -> List[str]:
    """
    Extract one or more IPC section numbers from a cross-reference string.

    Important fix:
    The previous version searched only ~120 characters after the word IPC.
    That truncated long mappings and often returned only the first 2-3 IPC sections.

    Handles examples like:
      Equivalent IPC Section 420
      Equivalent IPC Sections 406 and 409
      Equivalent IPC Sections 277, 278, 284 and 285
      IPC Sections 463 to 477A
      IPC Section 54 & 55
      IPC Section 304-A
      Indian Penal Code Sections 153A, 153B, 295A
    """
    if not text:
        return []

    upper = str(text).upper()
    upper = upper.replace("\xa0", " ")
    upper = upper.replace("–", "-").replace("—", "-")
    upper = re.sub(r"\s+", " ", upper).strip()

    # Remove obvious statute years/titles that otherwise add noise.
    upper = re.sub(r"\bINDIAN\s+PENAL\s+CODE\s*,?\s*1860\b", "IPC", upper)
    upper = re.sub(r"\bIPC\s*,?\s*1860\b", "IPC", upper)

    # Prefer the explicit mapping phrase, but do not cut after 120 chars.
    start_patterns = [
        r"EQUIVALENT\s+IPC\s+SECTIONS?",
        r"IPC\s+CROSS[- ]REFERENCE",
        r"CORRESPONDING\s+IPC\s+SECTIONS?",
        r"IPC\s+SECTIONS?",
        r"INDIAN\s+PENAL\s+CODE\s+SECTIONS?",
    ]

    stop_pattern = re.compile(
        r"\b(?:KEY\s+ELEMENTS|INGREDIENTS|EXPLANATION|PUNISHMENT|CLASSIFICATION|"
        r"COGNIZABLE|BAILABLE|TRIABLE|EXAMPLE|ILLUSTRATION|FAQ|RELATED|NEED\s+LEGAL|"
        r"BNS\s+SECTION|BHARATIYA\s+NYAYA\s+SANHITA|COMMENTS?|NOTE:)\b",
        flags=re.I,
    )

    snippets = []
    for pat in start_patterns:
        for m in re.finditer(pat, upper, flags=re.I):
            snippet = upper[m.start():]
            stop = stop_pattern.search(snippet, pos=max(1, m.end() - m.start()))
            if stop:
                snippet = snippet[:stop.start()]
            snippets.append(snippet)

    if not snippets:
        snippets = [upper]

    found = []

    for snippet in snippets:
        # Remove BNS numbers near the beginning of the page title to avoid mixing them with IPC.
        snippet = re.sub(r"\bBNS\s+SECTION\s+\d{1,3}(?:\([0-9A-Z]+\))?\b", " ", snippet)

        # Expand ranges like 463 to 477A / 463-477A. Keep every section only if range is short;
        # otherwise keep endpoints and mark for later verification by note/report.
        range_matches = re.findall(
            r"\b(\d{1,3}[A-Z]{0,2})\s*(?:TO|-)\s*(\d{1,3}[A-Z]{0,2})\b",
            snippet,
            flags=re.I,
        )
        for a, b in range_matches:
            sa = normalize_ipc_section(a)
            sb = normalize_ipc_section(b)
            if not sa or not sb:
                continue
            try:
                na = int(re.match(r"\d+", sa).group())
                nb = int(re.match(r"\d+", sb).group())
                if 0 <= nb - na <= 25 and sa.isdigit() and sb.isdigit():
                    for n in range(na, nb + 1):
                        found.append(str(n))
                else:
                    found.extend([sa, sb])
            except Exception:
                found.extend([sa, sb])

        # Main extraction: find all IPC-looking section numbers in the full snippet.
        # Supports 304A, 498-A, 120 B, 477A, etc.
        for m in re.finditer(r"\b\d{1,3}\s*-?\s*[A-Z]{0,2}\b", snippet):
            sec = normalize_ipc_section(m.group(0))
            if sec:
                found.append(sec)

    # Deduplicate preserving order.
    seen = set()
    out = []
    for sec in found:
        if sec not in seen:
            out.append(sec)
            seen.add(sec)

    return out


def infer_mapping_type(ipc_list: List[str], note: str) -> Tuple[str, str, str]:
    note_lower = note.lower()

    if not ipc_list:
        if "new" in note_lower or "no equivalent" in note_lower or "-" == note.strip():
            return "new_bns_only", "new_bns_only", "No clear equivalent IPC section found"
        return "needs_check", "needs_check", "No IPC section extracted"

    if len(ipc_list) == 1:
        if "similar" in note_lower or "replaced" in note_lower or "changed" in note_lower:
            return "similar_or_changed", "one_to_one", "One IPC extracted but note indicates change/similarity"
        return "equivalent", "one_to_one", "One equivalent IPC section extracted"

    return "equivalent_or_grouped", "many_ipc_to_one_bns", "Multiple IPC sections extracted for one BNS section"


def discover_section_urls_from_index(html: str, index_url: str) -> Dict[str, str]:
    soup = BeautifulSoup(html, "lxml")
    urls = {}

    for a in soup.find_all("a"):
        href = a.get("href") or ""
        text = clean_text(a.get_text(" ", strip=True))
        joined = f"{text} {href}"

        m = re.search(r"section[-/ ](\d{1,3})\b", joined, flags=re.I)
        if not m:
            # Also catch page titles like BNS Section 318.
            m = re.search(r"BNS\s+Section\s+(\d{1,3})\b", joined, flags=re.I)

        if not m:
            continue

        sec = normalize_bns_section(m.group(1))
        if not sec:
            continue

        urls[sec] = urljoin(index_url, href)

    return urls


def load_html_from_local_or_web(
    url: str,
    cache_path: Path,
    html_file: Optional[str],
    session: Optional[requests.Session],
    sleep_seconds: float,
) -> Tuple[str, str, str]:
    """Return html, final_url, source_type."""
    if html_file:
        path = Path(html_file)
        if not path.exists():
            raise FileNotFoundError(f"Local HTML not found: {path}")
        html = path.read_text(encoding="utf-8", errors="ignore")
        cache_path.write_text(html, encoding="utf-8")
        return html, url, "local_html"

    time.sleep(sleep_seconds)
    r = http_get(url, session=session)
    html = r.text
    cache_path.write_text(html, encoding="utf-8")
    return html, r.url, "web"


def extract_title(soup: BeautifulSoup, bns_section: str) -> str:
    candidates = []

    for tag in ["h1", "h2", "title"]:
        for el in soup.find_all(tag):
            txt = clean_text(el.get_text(" ", strip=True))
            if txt:
                candidates.append(txt)

    for txt in candidates:
        # Examples: BNS Section 318 - Cheating | Bharatiya...
        m = re.search(rf"(?:BNS\s+)?Section\s+{re.escape(str(bns_section))}\s*[-–—:]\s*(.*?)(?:\||$)", txt, flags=re.I)
        if m:
            title = clean_text(m.group(1))
            if title:
                return title

    # fallback: strip website name from first heading
    if candidates:
        txt = candidates[0]
        txt = re.sub(r"\|.*$", "", txt).strip()
        txt = re.sub(rf"^(?:BNS\s+)?Section\s+{re.escape(str(bns_section))}\s*[-–—:]?\s*", "", txt, flags=re.I)
        return clean_text(txt)

    return ""


def extract_cross_reference_block(soup: BeautifulSoup) -> str:
    """
    Extract the full block near 'IPC Cross-Reference' or 'Equivalent IPC Section'.

    Important fix:
    The previous version used only 8 lines after the heading. Some TrueLawyer pages
    list many equivalent IPC sections across more lines, so the list got truncated.
    This version keeps reading until the next major content heading.
    """
    text = soup.get_text("\n", strip=True)
    lines = [clean_text(x) for x in text.splitlines() if clean_text(x)]

    start_keywords = (
        "ipc cross-reference",
        "ipc cross reference",
        "equivalent ipc",
        "corresponding ipc",
    )

    stop_re = re.compile(
        r"^(?:Key Elements|Ingredients|Explanation|Punishment|Classification|"
        r"Cognizable|Bailable|Triable|Example|Illustration|FAQs?|Related|"
        r"Need Legal Help|Find Criminal|Comments?|Share|Previous|Next)\b",
        flags=re.I,
    )

    blocks = []
    for i, line in enumerate(lines):
        lower = line.lower()
        if any(k in lower for k in start_keywords):
            block_lines = []
            for j in range(i, min(len(lines), i + 60)):
                # Stop only after we captured at least the heading + one data line.
                if j > i + 1 and stop_re.search(lines[j]):
                    break
                block_lines.append(lines[j])
            blocks.append(" | ".join(block_lines))

    if blocks:
        return clean_text(" || ".join(blocks))

    # Fallback over full text; keep a much larger window than before.
    m = re.search(
        r"(IPC\s+Cross[- ]Reference.*?)(?:Need\s+Legal\s+Help|Find\s+Criminal|Key\s+Elements|Ingredients|Explanation|©|$)",
        text,
        flags=re.I | re.S,
    )
    if m:
        return clean_text(m.group(1))

    m = re.search(
        r"(Equivalent\s+IPC\s+Sections?.{0,2500})(?:Need\s+Legal\s+Help|Find\s+Criminal|Key\s+Elements|Ingredients|Explanation|©|$)",
        text,
        flags=re.I | re.S,
    )
    if m:
        return clean_text(m.group(1))

    return ""


def parse_bns_section_page(html: str, url: str, bns_section: str) -> MappingRow:
    soup = BeautifulSoup(html, "lxml")
    title = extract_title(soup, bns_section)
    cross_ref = extract_cross_reference_block(soup)
    ipc_list = split_ipc_sections(cross_ref)
    relation, mapping_type, auto_note = infer_mapping_type(ipc_list, cross_ref)

    quality_flag = "ok"
    notes = []

    if not title:
        quality_flag = "needs_check"
        notes.append("BNS title not extracted")

    if not cross_ref:
        quality_flag = "needs_check"
        notes.append("IPC cross-reference block not found")

    if not ipc_list:
        if quality_flag == "ok":
            quality_flag = "needs_check"
        notes.append("No IPC section extracted")

    if auto_note:
        notes.append(auto_note)

    return MappingRow(
        bns_section=str(bns_section),
        bns_title=title,
        ipc_sections="|".join(ipc_list),
        ipc_section_list=ipc_list,
        relation=relation,
        mapping_type=mapping_type,
        note="; ".join(notes),
        source_url=url,
        source_type="truelawyer",
        quality_flag=quality_flag,
        raw_cross_reference_text=cross_ref,
    )


def read_local_section_html(input_dir: Path, section: str) -> Optional[Path]:
    candidates = [
        input_dir / f"section-{section}.html",
        input_dir / f"section_{section}.html",
        input_dir / f"bns_section_{section}.html",
        input_dir / f"{section}.html",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def scrape_mappings(
    out_dir: Path,
    index_url: str,
    html_file: Optional[str],
    input_dir: Optional[str],
    start_section: int,
    end_section: int,
    sleep_seconds: float,
    use_index_discovery: bool,
) -> List[MappingRow]:
    ensure_dir(out_dir)
    source_dir = out_dir / "source_html"
    ensure_dir(source_dir)

    session = build_session()

    discovered_urls = {}
    if use_index_discovery:
        try:
            index_html, final_url, source_type = load_html_from_local_or_web(
                url=index_url,
                cache_path=source_dir / "truelawyer_bns_index.html",
                html_file=html_file,
                session=session,
                sleep_seconds=sleep_seconds,
            )
            discovered_urls = discover_section_urls_from_index(index_html, final_url)
            print(f"[INDEX] Discovered section URLs: {len(discovered_urls)}")
        except Exception as e:
            print(f"[WARN] Could not discover URLs from index page: {e}")
            print("[WARN] Falling back to /section-<N> URL template.")

    local_dir = Path(input_dir) if input_dir else None
    rows = []

    for n in tqdm(range(start_section, end_section + 1), desc="Scraping BNS section pages"):
        sec = str(n)
        url = discovered_urls.get(sec, DEFAULT_SECTION_URL_TEMPLATE.format(section=sec))
        html = None
        source_type = "web"

        # Local page mode for Cloudflare/403 or manually saved pages.
        if local_dir:
            local_path = read_local_section_html(local_dir, sec)
            if local_path:
                html = local_path.read_text(encoding="utf-8", errors="ignore")
                source_type = "local_html"
                url = str(local_path)

        if html is None:
            try:
                time.sleep(sleep_seconds)
                r = http_get(url, session=session)
                html = r.text
                url = r.url
                (source_dir / f"section-{sec}.html").write_text(html, encoding="utf-8")
            except Exception as e:
                rows.append(MappingRow(
                    bns_section=sec,
                    bns_title="",
                    ipc_sections="",
                    ipc_section_list=[],
                    relation="needs_check",
                    mapping_type="needs_check",
                    note=f"Failed to fetch page: {e}",
                    source_url=url,
                    source_type="truelawyer",
                    quality_flag="fetch_error",
                    raw_cross_reference_text="",
                ))
                continue

        row = parse_bns_section_page(html, url, sec)
        row.source_type = source_type if source_type == "local_html" else "truelawyer"
        rows.append(row)

    return rows


def build_ipc_to_bns(rows: List[MappingRow]) -> pd.DataFrame:
    inv = []
    for row in rows:
        if not row.ipc_section_list:
            inv.append({
                "ipc_section": "",
                "bns_section": row.bns_section,
                "bns_title": row.bns_title,
                "relation": row.relation,
                "mapping_type": row.mapping_type,
                "note": row.note,
                "source_url": row.source_url,
                "quality_flag": row.quality_flag,
            })
            continue

        for ipc in row.ipc_section_list:
            inv.append({
                "ipc_section": ipc,
                "bns_section": row.bns_section,
                "bns_title": row.bns_title,
                "relation": row.relation,
                "mapping_type": row.mapping_type,
                "note": row.note,
                "source_url": row.source_url,
                "quality_flag": row.quality_flag,
            })

    df = pd.DataFrame(inv)
    if not df.empty:
        df = df.sort_values(["ipc_section", "bns_section"], key=lambda col: col.map(str))
    return df


def save_outputs(rows: List[MappingRow], out_dir: Path) -> None:
    ensure_dir(out_dir)
    raw_rows = [asdict(r) for r in rows]

    bns_to_ipc = []
    for r in rows:
        bns_to_ipc.append({
            "bns_section": r.bns_section,
            "bns_title": r.bns_title,
            "ipc_sections": r.ipc_sections,
            "relation": r.relation,
            "mapping_type": r.mapping_type,
            "note": r.note,
            "source_url": r.source_url,
            "source_type": r.source_type,
            "quality_flag": r.quality_flag,
            "raw_cross_reference_text": r.raw_cross_reference_text,
        })

    df_bns = pd.DataFrame(bns_to_ipc)
    df_bns.to_csv(out_dir / "truelawyer_bns_to_ipc_mapping.csv", index=False)

    df_ipc = build_ipc_to_bns(rows)
    df_ipc.to_csv(out_dir / "truelawyer_ipc_to_bns_mapping.csv", index=False)

    save_jsonl(raw_rows, out_dir / "truelawyer_bns_ipc_mapping_raw.jsonl")

    quality_counts = Counter(r.quality_flag for r in rows)
    mapping_counts = Counter(r.mapping_type for r in rows)
    total_ipc_refs = sum(len(r.ipc_section_list) for r in rows)
    max_ipc_refs_for_one_bns = max((len(r.ipc_section_list) for r in rows), default=0)
    bns_with_more_than_3_ipc_refs = [
        {
            "bns_section": r.bns_section,
            "bns_title": r.bns_title,
            "ipc_sections": r.ipc_sections,
            "raw_cross_reference_text": r.raw_cross_reference_text,
        }
        for r in rows if len(r.ipc_section_list) > 3
    ]

    report = {
        "total_bns_sections_processed": len(rows),
        "total_ipc_references_extracted": total_ipc_refs,
        "max_ipc_refs_for_one_bns": max_ipc_refs_for_one_bns,
        "bns_sections_with_more_than_3_ipc_refs": bns_with_more_than_3_ipc_refs,
        "quality_counts": dict(quality_counts),
        "mapping_type_counts": dict(mapping_counts),
        "needs_check_sections": [
            {
                "bns_section": r.bns_section,
                "bns_title": r.bns_title,
                "quality_flag": r.quality_flag,
                "note": r.note,
                "source_url": r.source_url,
                "raw_cross_reference_text": r.raw_cross_reference_text,
            }
            for r in rows if r.quality_flag != "ok"
        ],
    }

    (out_dir / "truelawyer_scrape_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n[SAVED]")
    print(out_dir / "truelawyer_bns_to_ipc_mapping.csv")
    print(out_dir / "truelawyer_ipc_to_bns_mapping.csv")
    print(out_dir / "truelawyer_bns_ipc_mapping_raw.jsonl")
    print(out_dir / "truelawyer_scrape_report.json")
    print("\n[REPORT]")
    print(json.dumps(report, ensure_ascii=False, indent=2)[:4000])


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape TrueLawyer BNS -> IPC mapping.")
    parser.add_argument("--index_url", type=str, default=DEFAULT_INDEX_URL)
    parser.add_argument("--html_file", type=str, default=None, help="Optional saved TrueLawyer BNS index page HTML.")
    parser.add_argument("--input_dir", type=str, default="data/statutes/truelawyer_mapping/source_html", help="Optional directory of saved section HTML files, e.g. section-318.html.")
    parser.add_argument("--out_dir", type=str, default="data/statutes/truelawyer_mapping")
    parser.add_argument("--start_section", type=int, default=1)
    parser.add_argument("--end_section", type=int, default=358)
    parser.add_argument("--sleep", type=float, default=0.7, help="Polite delay between requests.")
    parser.add_argument("--no_index_discovery", action="store_true", help="Do not parse index page; directly use /section-N URL template.")
    args = parser.parse_args()

    rows = scrape_mappings(
        out_dir=Path(args.out_dir),
        index_url=args.index_url,
        html_file=args.html_file,
        input_dir=args.input_dir,
        start_section=args.start_section,
        end_section=args.end_section,
        sleep_seconds=args.sleep,
        use_index_discovery=not args.no_index_discovery,
    )

    save_outputs(rows, Path(args.out_dir))


if __name__ == "__main__":
    main()
