import argparse
import json
import re
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

try:
    import faiss
except Exception:
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

from tqdm import tqdm


def clean_text(x):
    if x is None:
        return ""
    if isinstance(x, float) and pd.isna(x):
        return ""
    x = str(x).replace("\x00", " ").replace("\x0c", " ")
    return re.sub(r"\s+", " ", x).strip()


def load_jsonl(path):
    path = Path(path)
    rows = []
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[JSON ERROR] {path} line {line_no}: {e}")
    return rows


def save_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            json.dump(row, f, ensure_ascii=False, default=str)
            f.write("\n")


def parse_bool(value):
    s = clean_text(value).lower()
    return s in {"true", "1", "yes", "y"}


def split_semicolon_field(value):
    value = clean_text(value)
    if not value or value.lower() == "nan":
        return []
    return [clean_text(x) for x in re.split(r";|\|", value) if clean_text(x)]


def first_existing_value(row, keys, default=""):
    for key in keys:
        if key in row.index:
            val = row.get(key)
            txt = clean_text(val)
            if txt and txt.lower() != "nan":
                return val
    return default


def section_sort_key(sec):
    sec = clean_text(sec).upper()
    m = re.match(r"^(\d+)([A-Z]*)(?:\((\d+)\))?$", sec)
    if not m:
        return (999999, sec)
    return (int(m.group(1)), m.group(2), int(m.group(3) or 0))


def normalize_section_code(value, law="IPC"):
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    s = str(value).upper().strip()
    if not s or s == "NAN":
        return None
    for token in ["SECTIONS", "SECTION", "SEC.", "SEC", "IPC", "INDIAN PENAL CODE", "BNS", "BHARATIYA NYAYA SANHITA"]:
        s = s.replace(token, " ")
    s = s.strip()
    if law.upper() == "IPC":
        m = re.search(r"\b(\d{1,3})\s*-?\s*([A-Z]{0,2})\b", s)
        if not m:
            return None
        number = int(m.group(1)); suffix = m.group(2)
        if number < 1 or number > 511:
            return None
        return f"{number}{suffix}"
    m = re.search(r"\b(\d{1,3})(?:\(([0-9A-Z]+)\))?\s*([A-Z]{0,2})?\b", s)
    if not m:
        return None
    number = int(m.group(1)); par = m.group(2); suffix = m.group(3) or ""
    if number < 1 or number > 358:
        return None
    if par:
        return f"{number}({par})"
    if suffix:
        return f"{number}{suffix}"
    return str(number)


def extract_header_section(raw_text, law="IPC"):
    text = clean_text(raw_text)
    if not text:
        return None
    if law.upper() == "IPC":
        m = re.match(r"^\s*(\d{1,3}[A-Z]{0,2})\s*[\.\-–—]", text, flags=re.I)
        if m:
            return normalize_section_code(m.group(1), law="IPC")
    else:
        m = re.match(r"^\s*(\d{1,3})(?:\(([0-9A-Z]+)\))?\s*[\.\-–—]", text, flags=re.I)
        if m:
            return normalize_section_code(m.group(0), law="BNS")
    return None


def split_sections(value, law="IPC"):
    if value is None:
        return []
    if isinstance(value, float) and pd.isna(value):
        return []
    if isinstance(value, list):
        out = []
        for v in value:
            out.extend(split_sections(v, law=law))
        return sorted(set(out), key=section_sort_key)
    text = str(value).upper()
    for repl in ["READ WITH", "R/W", "U/S", "UNDER"]:
        text = text.replace(repl, "|")
    text = text.replace("&", "|").replace(" AND ", "|")
    for ch in [";", ",", "/"]:
        text = text.replace(ch, "|")
    out = []
    for part in re.split(r"\|+", text):
        part = clean_text(part)
        if not part:
            continue
        if law.upper() == "IPC":
            matches = re.findall(r"\b\d{1,3}\s*-?\s*[A-Z]{0,2}\b", part)
        else:
            matches = re.findall(r"\b\d{1,3}(?:\([0-9A-Z]+\))?\s*[A-Z]{0,2}\b", part)
        for m in matches:
            norm = normalize_section_code(m, law=law)
            if norm:
                out.append(norm)
    return sorted(set(out), key=section_sort_key)


def statute_quality_score(item):
    text = clean_text(item.get("bare_text", "")); flag = clean_text(item.get("quality_flag", "")).lower()
    score = 0
    if flag == "ok": score += 1000
    elif flag in {"short_text", "needs_check"}: score += 100
    score += min(len(text.split()), 2000)
    if clean_text(item.get("chapter", "")): score += 30
    if clean_text(item.get("chapter_no", "")): score += 30
    if clean_text(item.get("subheading", "")): score += 10
    if parse_bool(item.get("has_illustration", "")): score += 15
    return score


def load_statute_csv(path, law, keep_quality=("ok", "short_text", "needs_check", "unknown"), strict_bns_numeric=True):
    path = Path(path)
    if not path.exists():
        print(f"[WARN] Missing {law} statute CSV: {path}")
        return []
    df = pd.read_csv(path, dtype=str).fillna("")
    if "section" not in df.columns:
        raise ValueError(f"{path} missing required column: section")
    keep_quality = {x.lower() for x in keep_quality if x}
    rows = []; repaired = 0; dropped = 0
    for _, row in df.iterrows():
        raw_section = row.get("section")
        raw_text = clean_text(first_existing_value(row, ["raw_text", "clean_text", "text", "bare_text"], default=""))
        header_section = extract_header_section(raw_text, law=law)
        section = normalize_section_code(raw_section, law=law)
        if law.upper() == "IPC" and header_section and section and header_section != section:
            section_num = int(re.match(r"\d+", section).group())
            header_num = int(re.match(r"\d+", header_section).group())
            if header_num > section_num:
                section = header_section; repaired += 1
        if law.upper() == "BNS" and strict_bns_numeric:
            sec_txt = clean_text(section)
            if not re.match(r"^\d{1,3}$", sec_txt):
                dropped += 1; continue
            n = int(sec_txt)
            if n < 1 or n > 358:
                dropped += 1; continue
        if not section:
            dropped += 1; continue
        quality_flag = clean_text(row.get("quality_flag", ""))
        if keep_quality and quality_flag and quality_flag.lower() not in keep_quality:
            dropped += 1; continue
        text = clean_text(first_existing_value(row, ["clean_text", "text", "bare_text", "raw_text"], default=""))
        if not text:
            dropped += 1; continue
        title = clean_text(row.get("title", "")); chapter = clean_text(row.get("chapter", "")); chapter_no = clean_text(row.get("chapter_no", "")); subheading = clean_text(row.get("subheading", ""))
        category = clean_text(row.get("category", "")) or subheading or chapter
        item = {
            "source_type": f"{law.lower()}_statute", "law": law.upper(), "section": section, "title": title,
            "chapter": chapter, "chapter_no": chapter_no, "subheading": subheading, "category": category,
            "ingredients": split_semicolon_field(row.get("ingredients", "")), "keywords": split_semicolon_field(row.get("keywords", "")),
            "bare_text": text, "raw_text": raw_text, "has_illustration": parse_bool(row.get("has_illustration", "")),
            "illustrations": clean_text(row.get("illustrations", "")), "source_page": clean_text(row.get("source_page", "")),
            "source_url": clean_text(row.get("source_url", "")), "section_url": clean_text(row.get("section_url", "")),
            "quality_flag": quality_flag or "unknown", "notes": clean_text(row.get("notes", "")),
            "merged_from_sources": clean_text(row.get("merged_from_sources", "")), "chapter_source": clean_text(row.get("chapter_source", "")),
            "chapter_confidence": clean_text(row.get("chapter_confidence", "")),
        }
        rows.append(item)
    best = {}
    for item in rows:
        key = (item["law"], item["section"])
        if key not in best or statute_quality_score(item) > statute_quality_score(best[key]):
            best[key] = item
    out = sorted(best.values(), key=lambda x: section_sort_key(x["section"]))
    print(f"[{law}] loaded rows={len(df)}, kept_unique={len(out)}, repaired={repaired}, dropped={dropped}")
    return out


def make_statute_retrieval_text(item):
    parts = [f"{item.get('law','')} Section {item.get('section','')}: {item.get('title','')}"]
    if item.get("chapter_no") or item.get("chapter"): parts.append(f"Chapter: {item.get('chapter_no','')} {item.get('chapter','')}")
    if item.get("subheading"): parts.append(f"Subheading: {item.get('subheading')}")
    if item.get("category"): parts.append(f"Offence category: {item.get('category')}")
    if item.get("ingredients"): parts.append("Legal ingredients: " + "; ".join(item.get("ingredients", [])))
    if item.get("keywords"): parts.append("Keywords: " + "; ".join(item.get("keywords", [])))
    if item.get("bare_text"): parts.append("Bare provision text: " + item.get("bare_text", ""))
    if item.get("has_illustration") and item.get("illustrations"): parts.append("Illustrations: " + item.get("illustrations", ""))
    return "\n".join([p for p in parts if clean_text(p)])


def build_statute_chunks(csv_path, law, **loader_kwargs):
    rows = load_statute_csv(csv_path, law=law, **loader_kwargs)
    chunks = []
    for item in rows:
        sec = item["section"]
        chunks.append({
            "chunk_id": f"{law.upper()}_{sec}", "source_type": f"{law.lower()}_statute", "law": law.upper(), "section": sec,
            "title": item.get("title", ""), "chapter": item.get("chapter", ""), "chapter_no": item.get("chapter_no", ""),
            "subheading": item.get("subheading", ""), "category": item.get("category", ""), "ingredients": item.get("ingredients", []),
            "keywords": item.get("keywords", []), "ipc_sections": [sec] if law.upper() == "IPC" else [], "bns_sections": [sec] if law.upper() == "BNS" else [],
            "has_illustration": item.get("has_illustration", False), "illustrations": item.get("illustrations", ""), "quality_flag": item.get("quality_flag", ""),
            "source_page": item.get("source_page", ""), "source_url": item.get("source_url", ""), "section_url": item.get("section_url", ""),
            "text": make_statute_retrieval_text(item),
            "metadata": {"law": law.upper(), "section": sec, "title": item.get("title", ""), "chapter": item.get("chapter", ""), "chapter_no": item.get("chapter_no", ""), "subheading": item.get("subheading", ""), "quality_flag": item.get("quality_flag", ""), "source_url": item.get("source_url", ""), "section_url": item.get("section_url", ""), "source_page": item.get("source_page", "")},
        })
    return chunks


def mapping_type_from_lists(ipcs, bnss):
    if len(ipcs) == 1 and len(bnss) == 1: return "one_to_one"
    if len(ipcs) > 1 and len(bnss) == 1: return "many_ipc_to_one_bns"
    if len(ipcs) == 1 and len(bnss) > 1: return "one_ipc_to_many_bns"
    return "many_to_many"


def build_mapping_chunks(mapping_csv):
    path = Path(mapping_csv)
    if not path.exists():
        print(f"[WARN] Missing IPC-BNS mapping CSV: {path}"); return []
    df = pd.read_csv(path, dtype=str).fillna(""); cols = set(df.columns)
    chunks = []; pair_seen = set(); group_seen = set()
    if {"ipc_section", "bns_section"}.issubset(cols): mode = "ipc_to_bns"
    elif {"bns_section", "ipc_sections"}.issubset(cols): mode = "bns_to_ipc"
    else: raise ValueError(f"{path} must have either ipc_section,bns_section OR bns_section,ipc_sections. Found columns: {sorted(df.columns)}")
    for _, row in df.iterrows():
        if mode == "ipc_to_bns":
            ipcs = split_sections(row.get("ipc_section"), law="IPC"); bnss = split_sections(row.get("bns_section"), law="BNS")
        else:
            ipcs = split_sections(row.get("ipc_sections"), law="IPC"); bnss = split_sections(row.get("bns_section"), law="BNS")
        if not ipcs or not bnss: continue
        relation = clean_text(row.get("relation", "")); mapping_type = clean_text(row.get("mapping_type", "")) or mapping_type_from_lists(ipcs, bnss)
        note = clean_text(row.get("note", "")); quality_flag = clean_text(row.get("quality_flag", "")); source_url = clean_text(row.get("source_url", "")); raw_cross = clean_text(row.get("raw_cross_reference_text", "")); bns_title = clean_text(row.get("bns_title", ""))
        group_key = ("GROUP", tuple(ipcs), tuple(bnss))
        if group_key not in group_seen:
            group_seen.add(group_key)
            text = f"BNS Section(s) {', '.join(bnss)}{' (' + bns_title + ')' if bns_title else ''} map to IPC Section(s) {', '.join(ipcs)}. Relation: {relation or 'mapping'}. Mapping type: {mapping_type}."
            if note: text += f" Note: {note}."
            if raw_cross: text += f" Raw cross-reference: {raw_cross}."
            chunks.append({"chunk_id": f"MAP_GROUP_BNS_{'_'.join(bnss)}_IPC_{'_'.join(ipcs)}", "source_type": "ipc_bns_mapping", "law": "IPC_BNS_MAPPING", "ipc_sections": ipcs, "bns_sections": bnss, "relation": relation, "mapping_type": mapping_type, "quality_flag": quality_flag, "source_url": source_url, "text": text, "metadata": {"ipc_sections": ipcs, "bns_sections": bnss, "relation": relation, "mapping_type": mapping_type, "note": note, "quality_flag": quality_flag, "source_url": source_url}})
        for ipc in ipcs:
            for bns in bnss:
                key = (ipc, bns)
                if key in pair_seen: continue
                pair_seen.add(key)
                text = f"IPC Section {ipc} maps to BNS Section {bns}{' (' + bns_title + ')' if bns_title else ''}. Relation: {relation or 'mapping'}. Mapping type: {mapping_type}."
                if note: text += f" Note: {note}."
                chunks.append({"chunk_id": f"MAP_IPC_{ipc}_BNS_{bns}", "source_type": "ipc_bns_mapping_pair", "law": "IPC_BNS_MAPPING", "ipc_sections": [ipc], "bns_sections": [bns], "relation": relation, "mapping_type": mapping_type, "quality_flag": quality_flag, "source_url": source_url, "text": text, "metadata": {"ipc_section": ipc, "bns_section": bns, "relation": relation, "mapping_type": mapping_type, "note": note, "quality_flag": quality_flag, "source_url": source_url}})
    print(f"[MAPPING] rows={len(df)}, chunks={len(chunks)}, unique_pairs={len(pair_seen)}")
    return chunks


DOC_ID_KEYS = ["doc_id", "document_id", "documentId", "judgement_id", "judgment_id", "case_document_id", "file_id", "id"]
CASE_ID_KEYS = ["case_id", "caseId", "case_no", "case_number", "judgement_id", "judgment_id", "id"]
TEXT_KEYS = ["text", "facts", "fact", "case_facts", "description", "judgement", "judgment", "content", "case_text", "document", "body"]
IPC_KEY_HINTS = ["ipc", "section", "sections", "statute", "statutes", "charge", "charges", "offence", "offense", "label", "labels"]


def recursive_items(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v; yield from recursive_items(v)
    elif isinstance(obj, list):
        for item in obj: yield from recursive_items(item)


def get_first_value(record, keys, default=None):
    lower_map = {str(k).lower(): k for k in record.keys()}
    for key in keys:
        if key in record and record[key] not in [None, ""]: return record[key]
        lk = key.lower()
        if lk in lower_map:
            real_key = lower_map[lk]
            if record[real_key] not in [None, ""]: return record[real_key]
    return default


def extract_ipc_from_context_text(text):
    if not isinstance(text, str): return []
    upper = text.upper(); found = []
    patterns = [r"(?:IPC|INDIAN PENAL CODE)[^\d]{0,80}([0-9A-Z,\-/\s|]+)", r"(?:SECTION|SEC\.?|SECTIONS)\s+([0-9A-Z,\-/\s|]+)[^\n.;]{0,100}(?:IPC|INDIAN PENAL CODE)"]
    for pat in patterns:
        for m in re.findall(pat, upper): found.extend(split_sections(m, law="IPC"))
    return found


def extract_ipc_sections_from_record(record):
    sections = set()
    for key in ["ipc_sections", "ipc_section", "ipc", "labels", "label", "charges", "sections"]:
        if key in record: sections.update(split_sections(record[key], law="IPC"))
    for key, value in recursive_items(record):
        if any(hint in str(key).lower() for hint in IPC_KEY_HINTS):
            sections.update(split_sections(value, law="IPC"))
            if isinstance(value, str): sections.update(extract_ipc_from_context_text(value))
    for text_key in TEXT_KEYS:
        value = get_first_value(record, [text_key], default=None)
        if isinstance(value, str): sections.update(extract_ipc_from_context_text(value))
    sections = sorted(sections, key=section_sort_key)
    return sections if sections else ["NO_IPC_FOUND"]


def find_case_list_field(record):
    for key, value in record.items():
        if str(key).lower() in {"cases", "case_list", "examples", "items", "records"}:
            if isinstance(value, list) and value and isinstance(value[0], dict): return key
    return None


def normalize_training_jsonl_to_cases(records):
    case_rows = []
    for i, record in enumerate(records):
        if not isinstance(record, dict): continue
        doc_id = str(get_first_value(record, DOC_ID_KEYS, default=f"doc_{i:06d}")); case_list_key = find_case_list_field(record)
        if case_list_key:
            parent = {k: v for k, v in record.items() if k != case_list_key}
            for j, case in enumerate(record[case_list_key]):
                merged = {}; merged.update(parent); merged.update(case)
                case_id = get_first_value(case, CASE_ID_KEYS, default=f"{doc_id}_case_{j:04d}")
                merged["_source_jsonl_row"] = i; merged["_doc_id"] = doc_id; merged["_case_id"] = str(case_id); merged["_case_index_inside_document"] = j
                case_rows.append(merged)
        else:
            case_id = get_first_value(record, CASE_ID_KEYS, default=doc_id); merged = dict(record)
            merged["_source_jsonl_row"] = i; merged["_doc_id"] = doc_id; merged["_case_id"] = str(case_id); merged["_case_index_inside_document"] = 0
            case_rows.append(merged)
    return case_rows


def chunk_text(text, max_words=350, overlap_words=60):
    text = clean_text(text)
    if not text: return []
    words = text.split()
    if len(words) <= max_words: return [text]
    chunks = []; start = 0
    while start < len(words):
        end = start + max_words; chunks.append(" ".join(words[start:end]))
        if end >= len(words): break
        start = max(0, end - overlap_words)
    return chunks

def extract_gold_ipc_from_statute_field(record):
    """
    Use dataset gold labels from statute/statutes field only.
    Do not extract labels from fact text.
    """

    statute_value = None

    for key in ["statute", "statutes", "labels", "label"]:
        if key in record and record[key] not in [None, "", []]:
            statute_value = record[key]
            break

    if statute_value is None:
        return ["NO_IPC_FOUND"]

    ipc_sections = []

    if isinstance(statute_value, list):
        values = statute_value
    else:
        values = [statute_value]

    for value in values:
        text = str(value).upper()

        # Match IPC 147, IPC Section 147, Section 147 IPC, 147
        matches = re.findall(r"(?:IPC\s*)?(?:SECTION\s*)?(\d{1,3}[A-Z]?)", text)

        for m in matches:
            sec = normalize_section_code(m, law="IPC")
            if sec:
                ipc_sections.append(sec)

    ipc_sections = sorted(set(ipc_sections), key=lambda x: (int(re.match(r"\d+", x).group()), x))

    if not ipc_sections:
        return ["NO_IPC_FOUND"]

    return ipc_sections

def build_case_chunks(train_jsonl, max_words=350, overlap_words=60):
    if not train_jsonl:
        return [], pd.DataFrame(columns=["doc_id", "case_id", "ipc_sections", "num_ipc_sections", "source_jsonl_row"])
    records = load_jsonl(train_jsonl); cases = normalize_training_jsonl_to_cases(records)
    chunks = []; metadata_rows = []
    for i, row in enumerate(tqdm(cases, desc="Building case chunks")):
        doc_id = str(row.get("_doc_id", f"doc_{i:06d}")); case_id = str(row.get("_case_id", doc_id))
        text = clean_text(get_first_value(row, TEXT_KEYS, default="")); mentioned_ipc_sections = extract_ipc_sections_from_record(row) 
        ipc_sections = extract_gold_ipc_from_statute_field(row)
        metadata_rows.append({"doc_id": doc_id, "case_id": case_id,"mentioned_ipc_sections": "|".join(mentioned_ipc_sections), "ipc_sections": "|".join(ipc_sections), "num_ipc_sections": len([x for x in ipc_sections if x != "NO_IPC_FOUND"]), "source_jsonl_row": row.get("_source_jsonl_row")})
        if not text: continue
        for j, case_chunk in enumerate(chunk_text(text, max_words=max_words, overlap_words=overlap_words)):
            retrieval_text = f"Legal case example.\nDocument ID: {doc_id}\nCase ID: {case_id}\nKnown IPC labels from training data: {', '.join(ipc_sections)}\nCase text: {case_chunk}"
            chunks.append({"chunk_id": f"CASE_{doc_id}_{case_id}_{j}", "source_type": "case_example", "law": "CASE_DATA", "doc_id": doc_id, "case_id": case_id, "chunk_no": j, "ipc_sections": ipc_sections, "bns_sections": [], "text": retrieval_text, "raw_case_text_chunk": case_chunk, "metadata": {"doc_id": doc_id, "case_id": case_id, "chunk_no": j, "ipc_sections": ipc_sections, "source_jsonl_row": row.get("_source_jsonl_row")}})
    return chunks, pd.DataFrame(metadata_rows)


def build_faiss_index(chunks, out_dir, index_name, embedding_model_name, batch_size=64):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if not chunks:
        print(f"[WARN] No chunks for index: {index_name}"); return
    if faiss is None: raise RuntimeError("faiss is not installed. Install faiss-cpu or run with --skip_index.")
    if SentenceTransformer is None: raise RuntimeError("sentence-transformers is not installed. Install it or run with --skip_index.")
    texts = [x["text"] for x in chunks]
    print(f"\n[INDEX] Building {index_name}; chunks={len(chunks)}; model={embedding_model_name}")
    model = SentenceTransformer(embedding_model_name)
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1]); index.add(embeddings)
    faiss.write_index(index, str(out_dir / f"{index_name}.faiss")); save_jsonl(chunks, out_dir / f"{index_name}_metadata.jsonl")
    print(f"Saved: {out_dir / f'{index_name}.faiss'}"); print(f"Saved: {out_dir / f'{index_name}_metadata.jsonl'}")


def write_search_script(out_dir, vector_dir, embedding_model_name):
    out_dir = Path(out_dir); script_path = out_dir / "search_legal_kb.py"
    script = """import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

VECTOR_DIR = Path(r'{vector_dir}')
EMBEDDING_MODEL = '{embedding_model_name}'

def load_jsonl(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

class LegalKBSearcher:
    def __init__(self, index_name='combined'):
        self.index_path = VECTOR_DIR / f'{{index_name}}.faiss'
        self.meta_path = VECTOR_DIR / f'{{index_name}}_metadata.jsonl'
        self.index = faiss.read_index(str(self.index_path))
        self.metadata = load_jsonl(self.meta_path)
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def search(self, query, top_k=10, source_type=None, ipc_filter=None, bns_filter=None, law=None):
        q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype('float32')
        scores, ids = self.index.search(q, top_k * 8)
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            item = self.metadata[idx]
            if source_type and item.get('source_type') != source_type:
                continue
            if law and item.get('law') != law:
                continue
            if ipc_filter and ipc_filter not in item.get('ipc_sections', []):
                continue
            if bns_filter and bns_filter not in item.get('bns_sections', []):
                continue
            results.append({{
                'score': float(score),
                'chunk_id': item.get('chunk_id'),
                'source_type': item.get('source_type'),
                'law': item.get('law'),
                'ipc_sections': item.get('ipc_sections', []),
                'bns_sections': item.get('bns_sections', []),
                'title': item.get('title', ''),
                'chapter': item.get('chapter', ''),
                'subheading': item.get('subheading', ''),
                'text': item.get('text', '')[:1800],
            }})
            if len(results) >= top_k:
                break
        return results

if __name__ == '__main__':
    searcher = LegalKBSearcher(index_name='combined')
    facts = 'The accused deceived the complainant and dishonestly induced him to transfer money.'
    for i, r in enumerate(searcher.search(facts, top_k=10), start=1):
        print('=' * 100)
        print('Rank:', i)
        print('Score:', r['score'])
        print('Source:', r['source_type'])
        print('Law:', r['law'])
        print('IPC:', r['ipc_sections'])
        print('BNS:', r['bns_sections'])
        print('Title:', r['title'])
        print(r['text'])
""".format(vector_dir=vector_dir, embedding_model_name=embedding_model_name)
    script_path.write_text(script, encoding="utf-8"); print(f"Saved search script: {script_path}")


def make_reports(ipc_chunks, bns_chunks, mapping_chunks, case_chunks, case_metadata_df, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); case_metadata_df.to_csv(out_dir / "case_metadata.csv", index=False)
    if not case_metadata_df.empty:
        cases_per_doc = case_metadata_df.groupby("doc_id")["case_id"].nunique().reset_index().rename(columns={"case_id": "number_of_cases"}).sort_values("number_of_cases", ascending=False)
        cases_per_doc.to_csv(out_dir / "cases_per_document.csv", index=False)
    ipc_master = {s for c in ipc_chunks for s in c.get("ipc_sections", [])}; bns_master = {s for c in bns_chunks for s in c.get("bns_sections", [])}; map_ipc = {s for c in mapping_chunks for s in c.get("ipc_sections", [])}; map_bns = {s for c in mapping_chunks for s in c.get("bns_sections", [])}
    train_ipc_counter = Counter()
    if not case_metadata_df.empty:
        for labels in case_metadata_df.get("ipc_sections", []):
            for label in str(labels).split("|"):
                label = clean_text(label)
                if label: train_ipc_counter[label] += 1
    train_sections = {s for s in train_ipc_counter if s != "NO_IPC_FOUND"}
    coverage = {"num_ipc_master_sections": len(ipc_master), "num_bns_master_sections": len(bns_master), "num_mapping_chunks": len(mapping_chunks), "num_mapping_ipc_sections": len(map_ipc), "num_mapping_bns_sections": len(map_bns), "num_train_ipc_sections": len(train_sections), "num_train_sections_missing_from_ipc_master": len(train_sections - ipc_master), "num_ipc_master_sections_unseen_in_train": len(ipc_master - train_sections) if train_sections else len(ipc_master), "num_case_chunks": len(case_chunks)}
    (out_dir / "kb_coverage_summary.json").write_text(json.dumps(coverage, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame({"ipc_section": sorted(train_sections - ipc_master, key=section_sort_key)}).to_csv(out_dir / "train_ipc_missing_from_ipc_master.csv", index=False)
    pd.DataFrame({"ipc_section": sorted(ipc_master - train_sections, key=section_sort_key)}).to_csv(out_dir / "ipc_master_unseen_in_train.csv", index=False)
    pd.DataFrame({"bns_section": sorted(map_bns - bns_master, key=section_sort_key)}).to_csv(out_dir / "mapping_bns_missing_from_bns_master.csv", index=False)
    pd.DataFrame({"ipc_section": sorted(map_ipc - ipc_master, key=section_sort_key)}).to_csv(out_dir / "mapping_ipc_missing_from_ipc_master.csv", index=False)
    print("\n[REPORTS]"); print(json.dumps(coverage, indent=2)); print(f"Saved reports to: {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_jsonl", type=str, default="output_ipc_split/train_80.jsonl", help="Optional training JSONL case file.")
    parser.add_argument("--ipc_csv", type=str,default="data/statutes/ipc_multisource/ipc_master.csv"); parser.add_argument("--bns_csv", type=str, default="data/statutes/bns_multisource/bns_master.csv"); parser.add_argument("--mapping_csv", type=str, default="data/statutes/truelawyer_mapping/truelawyer_bns_to_ipc_mapping.csv")
    parser.add_argument("--processed_dir", type=str, default="data/processed"); parser.add_argument("--vector_dir", type=str, default="vector_store")
    parser.add_argument("--embedding_model", type=str, default="BAAI/bge-small-en-v1.5"); parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--case_chunk_words", type=int, default=350); parser.add_argument("--case_overlap_words", type=int, default=60)
    parser.add_argument("--skip_index", action="store_true"); parser.add_argument("--include_bad_quality", action="store_true"); parser.add_argument("--no_strict_bns_numeric", action="store_true")
    args = parser.parse_args()
    processed_dir = Path(args.processed_dir); vector_dir = Path(args.vector_dir); processed_dir.mkdir(parents=True, exist_ok=True); vector_dir.mkdir(parents=True, exist_ok=True)
    keep_quality = () if args.include_bad_quality else ("ok", "short_text", "needs_check", "unknown")
    print("\n[1] Building complete IPC statute KB"); ipc_chunks = build_statute_chunks(args.ipc_csv, law="IPC", keep_quality=keep_quality); print("IPC statute chunks:", len(ipc_chunks))
    print("\n[2] Building complete BNS statute KB"); bns_chunks = []
    if args.bns_csv: bns_chunks = build_statute_chunks(args.bns_csv, law="BNS", keep_quality=keep_quality, strict_bns_numeric=not args.no_strict_bns_numeric)
    print("BNS statute chunks:", len(bns_chunks))
    print("\n[3] Building IPC-BNS mapping KB"); mapping_chunks = []
    if args.mapping_csv: mapping_chunks = build_mapping_chunks(args.mapping_csv)
    print("Mapping chunks:", len(mapping_chunks))
    print("\n[4] Building training case example KB"); case_chunks, case_metadata_df = build_case_chunks(args.train_jsonl, max_words=args.case_chunk_words, overlap_words=args.case_overlap_words); print("Case chunks:", len(case_chunks))
    all_chunks = ipc_chunks + bns_chunks + mapping_chunks + case_chunks
    print("\n[5] Saving KB chunks"); save_jsonl(ipc_chunks, processed_dir / "ipc_statute_kb.jsonl"); save_jsonl(bns_chunks, processed_dir / "bns_statute_kb.jsonl"); save_jsonl(mapping_chunks, processed_dir / "ipc_bns_mapping_kb.jsonl"); save_jsonl(case_chunks, processed_dir / "train_case_kb.jsonl"); save_jsonl(all_chunks, processed_dir / "combined_legal_kb.jsonl"); print("Saved:", processed_dir / "combined_legal_kb.jsonl")
    print("\n[6] Making reports"); make_reports(ipc_chunks, bns_chunks, mapping_chunks, case_chunks, case_metadata_df, processed_dir)
    if not args.skip_index:
        print("\n[7] Building vector indexes"); build_faiss_index(ipc_chunks, vector_dir, "ipc_statute", args.embedding_model, args.batch_size)
        if bns_chunks: build_faiss_index(bns_chunks, vector_dir, "bns_statute", args.embedding_model, args.batch_size)
        if mapping_chunks: build_faiss_index(mapping_chunks, vector_dir, "ipc_bns_mapping", args.embedding_model, args.batch_size)
        if case_chunks: build_faiss_index(case_chunks, vector_dir, "train_cases", args.embedding_model, args.batch_size)
        build_faiss_index(all_chunks, vector_dir, "combined", args.embedding_model, args.batch_size); print("\n[8] Writing search script"); write_search_script(processed_dir, str(vector_dir), args.embedding_model)
    else:
        print("\n[7] Skipped FAISS index building because --skip_index was used.")
    print("\nDONE."); print("KB chunks saved in:", processed_dir); print("Vector indexes saved in:", vector_dir)

if __name__ == "__main__":
    main()

#python make_legal_kb_compatible.py