"""
Measure Top-K retrieval hit rate for bilingual queries against
vectorstore/db_faiss.

Each test case: (query, language, expected_source_substring, expected_page_or_None)
A "hit" = any of the top-K retrieved chunks comes from the expected file
(and, if given, the expected page).
"""

import json
from dataclasses import dataclass, asdict
from typing import List, Optional

from src.rag import get_rag_chain, retrieve_bilingual, expand_query_debug


@dataclass
class Case:
    query: str
    lang: str                 # "en" or "fa"
    expected_file: str        # substring of filename, e.g. "python"
    expected_page: Optional[int] = None


# --- Edit these to match YOUR PDFs in data/ --------------------------------
CASES: List[Case] = [
    # English queries
    Case("What is Python?", "en", "python"),
    Case("What are Python lists?", "en", "python"),
    Case("How do you define a function in Python?", "en", "python"),

    # Persian queries (the previously failing ones)
    Case("پایتون چیست؟", "fa", "python"),
    Case("لیست در پایتون چیست؟", "fa", "python"),
    Case("چطور یک تابع در پایتون تعریف کنیم؟", "fa", "python"),
]


def is_hit(docs, case: Case) -> bool:
    for d in docs:
        src = str(d.metadata.get("source", "")).lower()
        page = d.metadata.get("page")
        if case.expected_file.lower() in src:
            if case.expected_page is None or page == case.expected_page:
                return True
    return False


def main(k: int = 6) -> None:
    db, _, llm = get_rag_chain()

    results = []
    hits_by_lang = {"en": [0, 0], "fa": [0, 0]}

    for case in CASES:
        docs, expanded = retrieve_bilingual(db, case.query, k=k, llm=llm)
        hit = is_hit(docs, case)

        results.append({
            **asdict(case),
            "hit": hit,
            "expanded": expanded,
            "top_sources": [
                f"{d.metadata.get('source', '?')}#p{d.metadata.get('page', '?')}"
                for d in docs
            ],
        })

        hits_by_lang[case.lang][1] += 1
        hits_by_lang[case.lang][0] += int(hit)

    print(f"\n=== Top-{k} Retrieval Hit Rate ===")
    for lang, (h, t) in hits_by_lang.items():
        if t:
            print(f"  {lang.upper()}: {h}/{t} = {h/t:.0%}")
    total_h = sum(v[0] for v in hits_by_lang.values())
    total_t = sum(v[1] for v in hits_by_lang.values())
    print(f"  OVERALL: {total_h}/{total_t} = {total_h/total_t:.0%}\n")

    with open("eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("Detailed results written to eval_results.json")


if __name__ == "__main__":
    main(k=6)