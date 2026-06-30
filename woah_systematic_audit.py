"""
woah_systematic_audit.py
========================
Systematic language-coverage audit of all 9 ALW/WOAH editions (2017-2025)
using the official ACL Anthology Python API.

Pulls every paper's title + abstract, searches for language mentions,
and produces:
  - woah_audit_full.csv       : one row per paper with all metadata + language flags
  - woah_audit_urdu.csv       : Urdu-relevant papers only (for manual review)
  - woah_audit_summary.csv    : language frequency table across all editions
  - woah_audit_report.txt     : human-readable summary report

Run from Anaconda Prompt (gpt_env):
    python woah_systematic_audit.py

Requires:
    pip install acl-anthology
"""

import csv
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")  # suppress schema mismatch warning

try:
    from acl_anthology import Anthology
except ImportError:
    print("ERROR: acl-anthology not installed. Run: pip install acl-anthology")
    sys.exit(1)


# ── Volume IDs for all 9 ALW/WOAH editions ───────────────────────────────────

VOLUMES = [
    ("ALW 1",    2017, "W17-30"),
    ("ALW 2",    2018, "W18-51"),
    ("ALW 3",    2019, "W19-35"),
    ("WOAH 4",   2020, "2020.alw-1"),
    ("WOAH 5",   2021, "2021.woah-1"),
    ("WOAH 6",   2022, "2022.woah-1"),
    ("WOAH 7",   2023, "2023.woah-1"),
    ("WOAH 8",   2024, "2024.woah-1"),
    ("WOAH 9",   2025, "2025.woah-1"),
]


# ── Language keyword sets ─────────────────────────────────────────────────────
# Each entry: display_name -> set of search strings (all lowercased at match time)
# Ordered from most specific to least to avoid false positives.

LANGUAGES = {
    "Urdu":           {"urdu", "nastaliq", "roman urdu", "urdu-english", "urdu english"},
    "Hindi":          {"hindi", "hinglish", "hindi-english"},
    "Bengali":        {"bengali", "bangla"},
    "Arabic":         {"arabic", "levantine", "gulf arabic", "egyptian arabic",
                       "moroccan arabic", "dialectal arabic"},
    "German":         {"german", "deutsch"},
    "Italian":        {"italian"},
    "Dutch":          {"dutch"},
    "Spanish":        {"spanish", "chilean", "iberian", "espanol"},
    "Portuguese":     {"portuguese", "brasil", "brazilian"},
    "French":         {"french"},
    "Turkish":        {"turkish"},
    "Greek":          {"greek"},
    "Indonesian":     {"indonesian", "bahasa"},
    "Mandarin":       {"mandarin", "chinese", "cantonese"},
    "Japanese":       {"japanese"},
    "Korean":         {"korean"},
    "Russian":        {"russian"},
    "Polish":         {"polish"},
    "Ukrainian":      {"ukrainian"},
    "Swahili":        {"swahili"},
    "Hausa":          {"hausa"},
    "Igbo":           {"igbo"},
    "Yoruba":         {"yoruba"},
    "Amharic":        {"amharic"},
    "Somali":         {"somali"},
    "Zulu":           {"zulu"},
    "Tagalog":        {"tagalog", "filipino"},
    "Tamil":          {"tamil"},
    "Telugu":         {"telugu"},
    "Punjabi":        {"punjabi"},
    "Sinhala":        {"sinhala", "sinhalese"},
    "Nepali":         {"nepali"},
    "Malay":          {"malay", "malaysian"},
    "Multilingual":   {"multilingual", "multi-lingual", "cross-lingual",
                       "cross lingual", "low-resource", "low resource",
                       "code-switch", "code switch", "code-mix", "code mix"},
    "English":        {"english"},   # catch-all, listed last
}


# ── Helper: extract text from anthology objects ───────────────────────────────

def _to_str(obj) -> str:
    """Convert title/abstract markup objects to plain text."""
    if obj is None:
        return ""
    try:
        return str(obj)
    except Exception:
        return ""


def detect_languages(text: str) -> list[str]:
    """Return sorted list of language names found in text."""
    t = text.lower()
    found = []
    for lang, keywords in LANGUAGES.items():
        for kw in keywords:
            if re.search(r'\b' + re.escape(kw) + r'\b', t):
                found.append(lang)
                break
    return sorted(found)


# ── Main audit ────────────────────────────────────────────────────────────────

def run_audit(output_dir: Path = Path(".")):
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading ACL Anthology (first run downloads ~50 MB from GitHub)...")
    anthology = Anthology.from_repo()
    print("Anthology loaded.\n")

    all_rows = []
    language_paper_counts = defaultdict(lambda: defaultdict(int))  # lang -> edition -> count
    language_total = defaultdict(int)
    edition_totals = {}
    urdu_papers = []

    for edition_name, year, vol_id in VOLUMES:
        print(f"Processing {edition_name} ({year})  [{vol_id}]")
        try:
            volume = anthology.get_volume(vol_id)
        except Exception as e:
            print(f"  WARNING: Could not load volume {vol_id}: {e}")
            continue

        papers = [p for p in volume.papers() if not getattr(p, 'is_frontmatter', False)]
        edition_totals[edition_name] = len(papers)
        print(f"  {len(papers)} papers found")

        for paper in papers:
            title_str   = _to_str(paper.title)
            abstract_str = _to_str(paper.abstract)
            combined    = f"{title_str} {abstract_str}"

            langs = detect_languages(combined)
            lang_str = "; ".join(langs) if langs else ""

            is_urdu = "Urdu" in langs
            url = f"https://aclanthology.org/{paper.full_id}"

            row = {
                "edition":    edition_name,
                "year":       year,
                "paper_id":   str(paper.full_id),
                "url":        url,
                "title":      title_str,
                "abstract":   abstract_str[:500] + "..." if len(abstract_str) > 500 else abstract_str,
                "languages_detected": lang_str,
                "is_urdu":    "YES" if is_urdu else "",
            }
            all_rows.append(row)

            if is_urdu:
                urdu_papers.append(row)

            for lang in langs:
                language_paper_counts[lang][edition_name] += 1
                language_total[lang] += 1

    # ── Write full CSV ────────────────────────────────────────────────────────
    full_path = output_dir / "woah_audit_full.csv"
    fieldnames = ["edition","year","paper_id","url","title","abstract",
                  "languages_detected","is_urdu"]
    with open(full_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nFull CSV written: {full_path}  ({len(all_rows)} rows)")

    # ── Write Urdu-only CSV ───────────────────────────────────────────────────
    urdu_path = output_dir / "woah_audit_urdu.csv"
    with open(urdu_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(urdu_papers)
    print(f"Urdu CSV written: {urdu_path}  ({len(urdu_papers)} rows)")

    # ── Write summary CSV ─────────────────────────────────────────────────────
    summary_path = output_dir / "woah_audit_summary.csv"
    edition_names = [e for e, _, _ in VOLUMES]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        headers = ["language", "total_papers"] + edition_names
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for lang in sorted(language_total, key=lambda x: -language_total[x]):
            row = {"language": lang, "total_papers": language_total[lang]}
            for ed in edition_names:
                row[ed] = language_paper_counts[lang].get(ed, 0)
            w.writerow(row)
    print(f"Summary CSV written: {summary_path}")

    # ── Write text report ─────────────────────────────────────────────────────
    report_path = output_dir / "woah_audit_report.txt"
    total_papers = len(all_rows)
    total_editions = len(edition_totals)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 72 + "\n")
        f.write("WOAH/ALW SYSTEMATIC LANGUAGE COVERAGE AUDIT\n")
        f.write("All 9 editions, 2017-2025\n")
        f.write("Method: ACL Anthology Python API, title + abstract keyword matching\n")
        f.write("=" * 72 + "\n\n")

        f.write(f"Total papers audited: {total_papers}\n")
        f.write(f"Editions covered:     {total_editions}\n\n")

        f.write("Papers per edition:\n")
        for ed, count in edition_totals.items():
            f.write(f"  {ed:<12} {count:>3} papers\n")

        f.write("\n" + "-" * 72 + "\n")
        f.write("LANGUAGE FREQUENCY (papers mentioning language in title/abstract)\n")
        f.write("-" * 72 + "\n")
        f.write(f"{'Language':<20} {'Total':>6}  {'ALW1':>5} {'ALW2':>5} {'ALW3':>5}"
                f" {'W4':>4} {'W5':>4} {'W6':>4} {'W7':>4} {'W8':>4} {'W9':>4}\n")
        f.write("-" * 72 + "\n")
        for lang in sorted(language_total, key=lambda x: -language_total[x]):
            counts = [language_paper_counts[lang].get(ed, 0) for ed, _, _ in VOLUMES]
            counts_str = "  ".join(f"{c:>3}" for c in counts)
            f.write(f"{lang:<20} {language_total[lang]:>6}   {counts_str}\n")

        f.write("\n" + "-" * 72 + "\n")
        f.write("URDU-SPECIFIC FINDINGS\n")
        f.write("-" * 72 + "\n")
        f.write(f"Papers mentioning Urdu: {language_total.get('Urdu', 0)}\n\n")

        if urdu_papers:
            f.write("Papers with Urdu mentions:\n")
            for p in urdu_papers:
                f.write(f"  [{p['edition']} {p['year']}] {p['title']}\n")
                f.write(f"  {p['url']}\n\n")
        else:
            f.write("  No papers with dedicated Urdu content detected.\n\n")

        f.write("\nNOTE: Keyword matching on titles and abstracts only.\n")
        f.write("Urdu papers flagged above should be manually reviewed to confirm\n")
        f.write("whether they are *dedicated* Urdu papers or merely mention Urdu\n")
        f.write("in passing (e.g. in a multilingual list).\n")
        f.write("Bengali total for comparison: "
                f"{language_total.get('Bengali', 0)} papers\n")

    print(f"Report written: {report_path}\n")
    print("=" * 50)
    print(f"URDU PAPERS DETECTED: {language_total.get('Urdu', 0)}")
    print(f"BENGALI PAPERS:       {language_total.get('Bengali', 0)}")
    print(f"ENGLISH PAPERS:       {language_total.get('English', 0)}")
    print(f"HINDI PAPERS:         {language_total.get('Hindi', 0)}")
    print("=" * 50)
    print("\nDone. Open woah_audit_report.txt for the full summary.")
    print("Open woah_audit_urdu.csv to manually review any Urdu hits.")


if __name__ == "__main__":
    # Output to current directory (same folder as script)
    run_audit(output_dir=Path("."))
