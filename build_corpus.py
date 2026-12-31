"""Builds data/reuters_headlines.csv from the Reuters-21578 corpus distributed with NLTK.

Each document becomes one row: the headline (first line) and the body (the rest).
Documents with a very short body or headline, and duplicate headlines, are dropped
so that every query has exactly one correct answer.
"""
import html
import re
from pathlib import Path

import pandas as pd
from nltk.corpus import reuters

ROOT = Path(__file__).parent

rows = []
for fid in reuters.fileids():
    headline, _, body = reuters.raw(fid).partition("\n")
    rows.append((fid, html.unescape(headline).strip(), re.sub(r"\s+", " ", html.unescape(body)).strip()))

d = pd.DataFrame(rows, columns=["id", "headline", "body"])
before = len(d)
d = d[(d.body.str.split().str.len() >= 30) & (d.headline.str.split().str.len() >= 3)]
d = d.drop_duplicates("headline").reset_index(drop=True)
(ROOT / "data").mkdir(exist_ok=True)
d.to_csv(ROOT / "data" / "reuters_headlines.csv", index=False)
print(f"{before} documents in the corpus, {len(d)} kept")
