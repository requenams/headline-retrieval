# Data

`reuters_headlines.csv` — 8,302 Reuters news stories, each with its headline and body.

- Source: the **Reuters-21578** collection as distributed with
  [NLTK](https://www.nltk.org/nltk_data/) (`corpora/reuters`), read in December 2026.
  It is a classic newswire benchmark of 10,788 stories from 1987.
- Built by `build_corpus.py`: the first line of each document is taken as the
  headline and the rest as the body, HTML entities are unescaped, and whitespace
  is collapsed.
- Dropped: stories with a body under 30 words or a headline under 3 words, and
  duplicate headlines, so that every query has exactly one correct answer.
  10,788 documents in, 8,302 out.
- The collection is distributed for research use. Nothing here redistributes it:
  the script downloads it through NLTK on your machine.
