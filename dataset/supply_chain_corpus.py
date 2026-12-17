#!/usr/bin/env python3
"""
Build a supply-chain news corpus from English Wikinews using the ontology.

    python supply_chain_corpus.py SupplyChainOntology_extra.ttl --harvest
    python supply_chain_corpus.py SupplyChainOntology_extra.ttl --top 25
    python supply_chain_corpus.py SupplyChainOntology_extra.ttl --parse-only
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import shutil
import sys
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from urllib.parse import quote

API = "https://en.wikinews.org/w/api.php"
USER_AGENT = "SupplyChainOntologyBot/2.0 (research; your.email@example.com)"

HARVEST_DIR = Path("wikinews_supplychain")
SELECT_DIR = Path("corpus_by_entity")
LOG_FILE = Path("run.log")

SLEEP = 0.6
PAGES_PER_TERM = 6
CAT_DEPTH = 2

# category -> crawl depth (None = CAT_DEPTH)
SEED_CATEGORIES = {
    "Transport": None, "Aviation": None, "Rail transport": None,
    "Road transport": None, "Shipping": None, "Maritime": None,
    "Trade": None, "Energy": None, "Oil": None, "Fuel": None,
    "Agriculture": None, "Manufacturing": None, "Mining": None, "Retail": None,
    "Labour": None, "Labor": None, "Strikes": None, "Trade unions": None,
    "Piracy": None, "Ports": None, "Tariffs": None, "Supply chain": None,
    "Economy and business": 1,
    "Disasters and accidents": 1,
}

# supply-chain specific classes; an article needs at least --min-core of them
CORE_CLASSES = {
    "MED_00450060",   # ShippingCompany
    "MED_00450062",   # Shipment
    "MED_00450057",   # Supplier
    "SCO_000010068",  # Manufacturing
    "SCO_000010070",  # Distribution
    "OTO_00020218",   # Ship
    "OTO_00020211",   # MeansofTransport
    "Storage", "Product", "ManufacturerCompany",
}

# labels not used as search terms
STOPLIST = {
    "activity", "operation", "procedure", "process", "place", "point",
    "feature", "geographic entity", "geographical feature", "temporal region",
    "time interval", "time region", "person", "role", "source", "end user",
    "rule", "guideline", "quantity", "amount", "unit", "measure",
    "unit of measure", "value", "cost", "price", "event", "organization",
    "product", "currency", "policy", "recipient", "customer",
}

log = logging.getLogger("scc")


def setup_logging(verbose: bool = True) -> None:
    log.setLevel(logging.DEBUG)
    fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%H:%M:%S"))
    fh.setLevel(logging.DEBUG)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    log.handlers = [fh, sh]


# ---------------------------------------------------------------------------
# Ontology
# ---------------------------------------------------------------------------

SUBJECT = r"(?:<[^>\s]+>|[A-Za-z][\w.-]*:[\w.-]+)"
BLOCK_RE = re.compile(rf"^(?P<subject>{SUBJECT})\s+(?P<body>.*?)\s*\.\s*$",
                      re.MULTILINE | re.DOTALL)
PREDICATE_RE = re.compile(rf"^(?P<pred>{SUBJECT})\s+(?P<obj>.*)$", re.DOTALL)
LITERAL_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')
COMMENT_RE = re.compile(r"^\s*#.*$", re.MULTILINE)
PREFIX_RE = re.compile(r"^\s*@(?:prefix|base)\b.*?\.\s*$", re.MULTILINE | re.I)

KIND_MAP = {
    "owl:Class": "Class",
    "owl:ObjectProperty": "ObjectProperty",
    "owl:DatatypeProperty": "DatatypeProperty",
    "owl:NamedIndividual": "NamedIndividual",
    "owl:AnnotationProperty": "AnnotationProperty",
}

_CONNECTORS = r"of|in|and|to|for|by|with|on|at"


@dataclass
class Entity:
    iri: str
    kind: str
    label: str = ""
    alt_labels: list[str] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)
    domain: list[str] = field(default_factory=list)
    range: list[str] = field(default_factory=list)
    wikidata_id: str = ""
    comment: str = ""

    @property
    def all_labels(self) -> list[str]:
        seen, out = set(), []
        for lbl in [self.label, *self.alt_labels]:
            k = lbl.lower().strip()
            if lbl and k not in seen:
                seen.add(k)
                out.append(lbl.strip())
        return out

    @property
    def local_name(self) -> str:
        return re.split(r"[#/:]", self.iri.strip("<>"))[-1]

    @property
    def is_core(self) -> bool:
        return self.local_name in CORE_CLASSES


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split on sep outside of quoted literals and <IRIs>."""
    parts, buf = [], []
    in_quote = in_iri = escape = False
    for ch in text:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if ch == "\\" and in_quote:
            buf.append(ch)
            escape = True
            continue
        if ch == '"':
            in_quote = not in_quote
        elif ch == "<" and not in_quote:
            in_iri = True
        elif ch == ">" and not in_quote:
            in_iri = False
        if ch == sep and not in_quote and not in_iri:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip()]


def camel_to_words(name: str) -> str:
    s = re.sub(rf"(?<=[a-z])({_CONNECTORS})(?=[A-Z])", r" \1 ", name)
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_ttl(path: str) -> list[Entity]:
    raw = Path(path).read_text(encoding="utf-8").replace("\r\n", "\n")
    raw = COMMENT_RE.sub("", PREFIX_RE.sub("", raw))

    entities: list[Entity] = []
    for block in BLOCK_RE.finditer(raw):
        subject, body = block.group("subject"), block.group("body")

        preds: dict[str, list[str]] = {}
        for chunk in _split_top_level(body, ";"):
            m = PREDICATE_RE.match(chunk.strip())
            if m:
                preds.setdefault(m.group("pred"), []).extend(
                    _split_top_level(m.group("obj"), ","))

        kind = next((KIND_MAP[t] for t in preds.get("rdf:type", []) if t in KIND_MAP), None)
        if kind not in {"Class", "ObjectProperty", "NamedIndividual"}:
            continue

        def lits(p):
            return [m.group(1) for v in preds.get(p, []) for m in LITERAL_RE.finditer(v)]

        def iris(p):
            return [v.split("@")[0].strip() for v in preds.get(p, []) if '"' not in v]

        local = re.split(r"[#/:]", subject.strip("<>"))[-1]
        entities.append(Entity(
            iri=subject, kind=kind,
            label=(lits("rdfs:label") or [camel_to_words(local)])[0],
            alt_labels=lits("rdfs:alternativeLabel") + lits("skos:altLabel"),
            parents=iris("rdfs:subClassOf") + iris("rdfs:subPropertyOf"),
            domain=iris("rdfs:domain"), range=iris("rdfs:range"),
            wikidata_id=(lits("sco:wikidataID") or [""])[0],
            comment=(lits("rdfs:comment") or [""])[0],
        ))
    return entities


def build_search_terms(entities: list[Entity],
                       kinds=("Class", "NamedIndividual")) -> list[str]:
    seen, terms = set(), []
    for e in entities:
        if e.kind not in kinds:
            continue
        for lbl in e.all_labels:
            phrase = camel_to_words(lbl) if " " not in lbl else lbl
            k = phrase.lower()
            if len(phrase) < 3 or k in STOPLIST or k in seen:
                continue
            seen.add(k)
            terms.append(phrase)
    return terms


def label_pattern(label: str) -> re.Pattern:
    """Whole word, case-insensitive, simple plurals allowed."""
    head, _, tail = label.rpartition(" ")
    plural = (rf"(?:{re.escape(tail)}|{re.escape(tail[:-1])}ies)"
              if tail.endswith("y") else rf"{re.escape(tail)}e?s?")
    return re.compile(rf"\b{re.escape(head) + ' ' if head else ''}{plural}\b", re.IGNORECASE)


def report_ontology(entities: list[Entity]) -> None:
    log.info("\n" + "=" * 66)
    log.info("ONTOLOGY")
    log.info("=" * 66)
    for kind in ("Class", "ObjectProperty", "NamedIndividual"):
        group = [e for e in entities if e.kind == kind]
        log.info(f"\n{kind} ({len(group)})")
        for e in group:
            flag = "*" if e.is_core else " "
            log.info(f" {flag} {e.label:<24} alt: {', '.join(e.alt_labels) or '-'}")
    log.info(f"\ntotal {len(entities)} entities, "
             f"{sum(len(e.all_labels) for e in entities)} labels, "
             f"{len(build_search_terms(entities))} search terms")


# ---------------------------------------------------------------------------
# Harvest
# ---------------------------------------------------------------------------

def _requests():
    try:
        import requests
        return requests
    except ImportError:
        raise SystemExit("harvesting needs `pip install requests`")


def api_get(session, params: dict) -> dict:
    params = {**params, "format": "json", "formatversion": "2"}
    for attempt in range(5):
        try:
            r = session.get(API, params=params, headers={"User-Agent": USER_AGENT}, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as exc:  
            wait = 2 ** attempt
            log.warning(f"    ! {exc} -- retry in {wait}s")
            time.sleep(wait)
    return {}


def api_get_all(session, params: dict, max_batches: int = 20):
    cont: dict = {}
    for _ in range(max_batches):
        data = api_get(session, {**params, **cont})
        if not data:
            return
        yield data
        if "continue" not in data:
            return
        cont = data["continue"]
        time.sleep(SLEEP)


def search_term(session, term: str) -> list[dict]:
    hits, seen = [], set()
    for data in api_get_all(session, {
            "action": "query", "list": "search", "srsearch": f'"{term}"',
            "srlimit": 50, "srnamespace": 0, "srsort": "relevance",
            "srprop": "timestamp|wordcount"}, max_batches=PAGES_PER_TERM):
        for h in data.get("query", {}).get("search", []):
            if h["pageid"] not in seen:
                seen.add(h["pageid"])
                hits.append(h)
    return hits


def crawl_category(session, name: str, depth: int,
                   visited: set[str] | None = None) -> list[dict]:
    visited = visited if visited is not None else set()
    title = name if name.startswith("Category:") else f"Category:{name}"
    if title in visited or depth < 0:
        return []
    visited.add(title)
    time.sleep(SLEEP)

    pages, subcats = [], []
    for data in api_get_all(session, {
            "action": "query", "list": "categorymembers", "cmtitle": title,
            "cmlimit": 500, "cmtype": "page|subcat"}, max_batches=10):
        for m in data.get("query", {}).get("categorymembers", []):
            (subcats if m["ns"] == 14 else pages).append(m)

    for sc in subcats:
        pages.extend(crawl_category(session, sc["title"], depth - 1, visited))
    return pages


def fetch_pages(session, pageids: list[int]) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for i in range(0, len(pageids), 50):
        data = api_get(session, {
            "action": "query", "pageids": "|".join(map(str, pageids[i:i + 50])),
            "prop": "revisions|categories|info", "rvprop": "content|timestamp",
            "rvslots": "main", "cllimit": "max", "inprop": "url"})
        for page in data.get("query", {}).get("pages", []):
            if "missing" in page:
                continue
            rev = (page.get("revisions") or [{}])[0]
            out[page["pageid"]] = {
                "pageid": page["pageid"], "title": page.get("title", ""),
                "url": page.get("fullurl", ""), "timestamp": rev.get("timestamp", ""),
                "wikitext": rev.get("slots", {}).get("main", {}).get("content", ""),
                "categories": [c["title"].replace("Category:", "")
                               for c in page.get("categories", [])]}
        if (i // 50) % 10 == 0:
            log.info(f"    fetched {len(out)}/{len(pageids)}")
        time.sleep(SLEEP)
    return out


def wikitext_to_text(wt: str) -> str:
    wt = re.sub(r"<ref[^>]*?/>", "", wt)
    wt = re.sub(r"<ref[^>]*>.*?</ref>", "", wt, flags=re.S)
    wt = re.sub(r"<!--.*?-->", "", wt, flags=re.S)
    for _ in range(2):
        wt = re.sub(r"\{\{[^{}]*\}\}", "", wt)
    wt = re.sub(r"\[\[(?:File|Image|Category):[^\]]*\]\]", "", wt, flags=re.I)
    wt = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", wt)
    wt = re.sub(r"\[\[([^\]]*)\]\]", r"\1", wt)
    wt = re.sub(r"\[https?://\S+\s([^\]]*)\]", r"\1", wt)
    wt = re.sub(r"'{2,}", "", wt)
    wt = re.sub(r"^[=]{2,}.*?[=]{2,}$", "", wt, flags=re.M)
    wt = re.sub(r"^[*#:;]+\s*", "", wt, flags=re.M)
    wt = re.sub(r"<[^>]+>", "", wt)
    return re.sub(r"\n{3,}", "\n\n", wt).strip()


def slugify(title: str, maxlen: int = 60) -> str:
    s = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    s = re.sub(r"[^\w\s-]", "", s).strip().lower()
    return re.sub(r"[-\s]+", "_", s)[:maxlen] or "untitled"


def harvest(entities: list[Entity], min_score: int, min_core: int) -> None:
    requests = _requests()
    session = requests.Session()
    terms = build_search_terms(entities)

    vocab = {lbl.lower(): (label_pattern(lbl), e.label, e.is_core)
             for e in entities for lbl in e.all_labels if len(lbl) >= 3}

    (HARVEST_DIR / "raw").mkdir(parents=True, exist_ok=True)
    found: dict[int, dict] = {}

    def add(pid, title, src, is_cat=False):
        rec = found.setdefault(pid, {"pageid": pid, "title": title, "terms": set(), "cats": set()})
        (rec["cats"] if is_cat else rec["terms"]).add(src)

    log.info("\n" + "=" * 66)
    log.info(f"HARVEST -- search ({len(terms)} terms)")
    log.info("=" * 66)
    for n, term in enumerate(terms, 1):
        for h in search_term(session, term):
            add(h["pageid"], h["title"], term)
        log.info(f"[{n}/{len(terms)}] {term:<28} unique: {len(found)}")
        time.sleep(SLEEP)

    log.info(f"\nHARVEST -- categories ({len(SEED_CATEGORIES)} seeds)")
    for cat, override in SEED_CATEGORIES.items():
        members = crawl_category(session, cat, CAT_DEPTH if override is None else override)
        if not members:
            log.info(f"  {cat:<26} (empty or missing)")
            continue
        for m in members:
            add(m["pageid"], m["title"], cat, is_cat=True)
        log.info(f"  {cat:<26} +{len(members):<6} unique: {len(found)}")

    log.info(f"\n{len(found)} candidates -- downloading")
    pages = fetch_pages(session, list(found))

    kept, rejected = 0, 0
    for pid, page in pages.items():
        text = wikitext_to_text(page["wikitext"])
        if len(text) < 200:
            rejected += 1
            continue
        blob = f'{page["title"]}\n{text}'
        hits = [lbl for lbl, (rx, _, _) in vocab.items() if rx.search(blob)]
        core = sum(1 for h in hits if vocab[h][2])
        if len(hits) < min_score or core < min_core:
            rejected += 1
            continue

        stem = f'{pid}_{slugify(page["title"])}'
        (HARVEST_DIR / "raw" / f"{stem}.txt").write_text(
            f'{page["title"]}\n{"=" * len(page["title"])}\n\n{text}\n', encoding="utf-8")
        kept += 1

    log.info(f"\nkept {kept}/{len(pages)} (rejected {rejected})")


# ---------------------------------------------------------------------------
# Top N articles per class
# ---------------------------------------------------------------------------

def count_entities(text: str, patterns) -> dict[str, dict]:
    found = {}
    for ent, pats in patterns.items():
        labels, total = {}, 0
        for lbl, rx in pats:
            n = len(rx.findall(text))
            if n:
                labels[lbl] = n
                total += n
        if total:
            found[ent] = {"mentions": total, "distinct_labels": len(labels), "labels": labels}
    return found


def write_report(summary: list[dict], n_files: int, n_selected: int, top_n: int) -> None:
    thin = [s for s in summary if s["articles_matching"] < top_n]
    md = ["# Corpus report", "",
          f"- source articles: **{n_files}**",
          f"- classes: **{len(summary)}**  |  cap: **{top_n}**",
          f"- distinct articles selected: **{n_selected}**",
          f"- classes at cap: **{len(summary) - len(thin)}/{len(summary)}**", "",
          "| class | matching | kept | max | median | min | capped |",
          "|---|---:|---:|---:|---:|---:|:--:|"]
    md += [f"| {s['entity']} | {s['articles_matching']} | {s['kept']} | "
           f"{s['max_mentions']} | {s['median_mentions']} | {s['min_mentions']} | "
           f"{'yes' if s['capped'] else 'no'} |" for s in summary]
    if thin:
        md += ["", "## Under-supplied classes", "",
               "Fewer articles than the cap exist in the corpus.", ""]
        md += [f"- **{s['entity']}** — {s['articles_matching']}" for s in thin]
    (SELECT_DIR / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def select_top_per_class(entities: list[Entity], top_n: int,
                         kinds: tuple[str, ...], copy_files: bool) -> None:
    patterns: dict[str, list[tuple[str, re.Pattern]]] = {}
    for e in entities:
        if e.kind not in kinds:
            continue
        pats = [(l, label_pattern(l)) for l in e.all_labels if len(l) >= 3]
        if pats:
            patterns.setdefault(e.label, []).extend(pats)

    raw_files = sorted((HARVEST_DIR / "raw").glob("*.txt"))
    if not raw_files:
        raise SystemExit(f"no articles in {HARVEST_DIR / 'raw'} -- run with --harvest")

    log.info("\n" + "=" * 66)
    log.info(f"SELECT -- top {top_n} per class over {len(raw_files)} articles")
    log.info("=" * 66)

    buckets: dict[str, list[dict]] = defaultdict(list)
    for n, path in enumerate(raw_files, 1):
        text = path.read_text(encoding="utf-8", errors="ignore")
        hits = count_entities(text, patterns)
        title = text.split("\n", 1)[0].strip()
        for ent, h in hits.items():
            buckets[ent].append({
                "file": path.name, "title": title,
                "url": f'https://en.wikinews.org/wiki/{quote(title.replace(" ", "_"))}',
                "published": "",
                "entity_mentions": h["mentions"],
                "entity_distinct_labels": h["distinct_labels"],
                "matched_labels": h["labels"],
                "distinct_entities_in_article": len(hits),
                "char_count": len(text)})
        if n % 500 == 0:
            log.info(f"  scanned {n}/{len(raw_files)}")

    SELECT_DIR.mkdir(exist_ok=True)
    summary, union = [], set()

    for ent in sorted(buckets, key=lambda e: -len(buckets[e])):
        rows = sorted(buckets[ent], key=lambda r: (-r["entity_mentions"],
                                                   -r["entity_distinct_labels"],
                                                   -r["distinct_entities_in_article"],
                                                   -r["char_count"]))
        top = rows[:top_n]
        union.update(r["file"] for r in top)

        folder = SELECT_DIR / re.sub(r"[^\w]+", "_", ent).strip("_")
        folder.mkdir(exist_ok=True)
        (folder / "top.json").write_text(json.dumps(top, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
        with open(folder / "top.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["rank", "file", "title", "entity_mentions",
                        "distinct_labels", "published", "url"])
            for i, r in enumerate(top, 1):
                w.writerow([i, r["file"], r["title"], r["entity_mentions"],
                            r["entity_distinct_labels"], r["published"], r["url"]])
        if copy_files:
            for r in top:
                shutil.copy2(HARVEST_DIR / "raw" / r["file"], folder / r["file"])

        mentions = [r["entity_mentions"] for r in top]
        summary.append({
            "entity": ent, "articles_matching": len(rows), "kept": len(top),
            "capped": len(rows) > top_n,
            "max_mentions": max(mentions) if mentions else 0,
            "median_mentions": mentions[len(mentions) // 2] if mentions else 0,
            "min_mentions": min(mentions) if mentions else 0})

    header = f"{'class':<26}{'matched':>9}{'kept':>7}{'max':>6}{'med':>6}{'min':>6}  cap"
    log.info("\n" + header)
    log.info("-" * len(header))
    for s in summary:
        log.info(f"{s['entity']:<26}{s['articles_matching']:>9}{s['kept']:>7}"
                 f"{s['max_mentions']:>6}{s['median_mentions']:>6}"
                 f"{s['min_mentions']:>6}{'   *' if s['capped'] else ''}")

    thin = [s for s in summary if s["articles_matching"] < top_n]
    log.info(f"\n{len(union)} distinct articles across {len(summary)} classes")
    log.info(f"{len(summary) - len(thin)}/{len(summary)} classes hit the {top_n} cap")
    if thin:
        log.info("under-supplied: " + ", ".join(
            f"{s['entity']}({s['articles_matching']})" for s in thin))

    write_report(summary, len(raw_files), len(union), top_n)
    log.info(f"\nreport -> {(SELECT_DIR / 'REPORT.md').resolve()}  |  log -> {LOG_FILE.resolve()}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ontology -> Wikinews corpus -> top N articles per class")
    ap.add_argument("ttl", help="path to the .ttl ontology")
    ap.add_argument("--harvest", action="store_true", help="crawl Wikinews first (otherwise reuse raw/)")
    ap.add_argument("--top", type=int, default=200, help="articles kept per class")
    ap.add_argument("--min-score", type=int, default=4,
                    help="distinct ontology labels an article must contain")
    ap.add_argument("--min-core", type=int, default=1,
                    help="supply-chain classes an article must contain (0 = off)")
    ap.add_argument("--kinds", nargs="*", default=["Class", "NamedIndividual"])
    ap.add_argument("--copy", action="store_true", help="copy the .txt files into each class folder")
    ap.add_argument("--parse-only", action="store_true", help="print the ontology and exit")
    args = ap.parse_args()

    setup_logging()
    entities = parse_ttl(args.ttl)
    report_ontology(entities)
    SELECT_DIR.mkdir(exist_ok=True)
    (SELECT_DIR / "ontology.json").write_text(
        json.dumps([asdict(e) for e in entities], indent=2, ensure_ascii=False), encoding="utf-8")

    if args.parse_only:
        return
    if args.harvest:
        harvest(entities, args.min_score, args.min_core)
    select_top_per_class(entities, args.top, tuple(args.kinds), args.copy)


if __name__ == "__main__":
    main()