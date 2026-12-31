"""Can a retriever find the right news story from its headline?

The retriever sets the ceiling of a RAG system: a generator can only use what it
is given. This measures that ceiling on 8,302 Reuters news stories, comparing four
retrievers on quality, speed and index size, and looking at where they fail.

Run: python analysis.py      (a few minutes on two cores)
Writes output/*.csv and figures/*.png and prints every figure quoted in the README.
"""
import pickle
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).parent
SEED = 7
N_QUERIES = 2000          # headlines used as queries
N_LATENCY = 300           # queries timed one at a time
TOPK = 10
SVD_DIMS = 300
RRF_K = 60                # constant of reciprocal rank fusion
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"BM25": "#257de0", "TF-IDF": "#00b894", "LSA (SVD 300)": "#f2a600",
          "Hybrid (BM25 + LSA)": "#f47230", "Hybrid (BM25 + TF-IDF)": "#7a4e9c"}

token = re.compile(r"[a-z0-9]+").findall


def words(s):
    return token(s.lower())


# ---------------------------------------------------------------- retrievers
class Bm25:
    name = "BM25"

    def fit(self, docs):
        self.m = BM25Okapi([words(t) for t in docs])
        return self

    def rank(self, query, k):
        s = self.m.get_scores(words(query))
        return np.argsort(-s)[:k]

    def rank_many(self, queries, k):
        return np.stack([self.rank(q, k) for q in queries])


class Tfidf:
    name = "TF-IDF"

    def __init__(self, svd=0):
        self.svd = svd
        if svd:
            self.name = f"LSA (SVD {svd})"

    def fit(self, docs):
        self.v = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2)
        X = self.v.fit_transform(docs)
        if self.svd:
            self.s = TruncatedSVD(self.svd, random_state=SEED)
            X = normalize(self.s.fit_transform(X))
        self.X = X
        return self

    def _embed(self, queries):
        Q = self.v.transform(queries)
        return normalize(self.s.transform(Q)) if self.svd else Q

    def rank(self, query, k):
        return self.rank_many([query], k)[0]

    def rank_many(self, queries, k):
        S = self._embed(queries) @ self.X.T
        S = np.asarray(S.todense()) if hasattr(S, "todense") else S
        return np.argsort(-S, axis=1)[:, :k]


def rrf(rankings, k):
    """Reciprocal rank fusion of several ranked lists."""
    out = []
    for lists in zip(*rankings):
        score = {}
        for ranked in lists:
            for pos, doc in enumerate(ranked):
                score[doc] = score.get(doc, 0.0) + 1.0 / (RRF_K + pos + 1)
        out.append([d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])[:k]])
    return np.array(out)


# ---------------------------------------------------------------- metrics
def quality(ranked, gold):
    hit = ranked == gold[:, None]
    pos = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)
    out = {f"recall@{k}": float(((pos > 0) & (pos <= k)).mean()) for k in (1, 3, 5, 10)}
    out["mrr@10"] = float(np.where(pos > 0, 1.0 / np.maximum(pos, 1), 0.0).mean())
    return out, pos


def index_size_mb(obj):
    """Pickled size, as a reproducible proxy for how much the index costs to hold."""
    return len(pickle.dumps(obj)) / 1e6


def latency_ms(retriever, queries):
    t = []
    for q in queries:
        a = time.perf_counter()
        retriever.rank(q, TOPK)
        t.append((time.perf_counter() - a) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95))


# ---------------------------------------------------------------- figures
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_recall(curves, path):
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    ks = np.arange(1, TOPK + 1)
    ends = []
    for name, v in curves.items():
        ax.plot(ks, v, color=COLORS[name], linewidth=2, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=0.8)
        ends.append([v[-1], name])
    ends.sort()
    for i in range(1, len(ends)):                       # keep the end labels apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.045)
    for y, name in ends:
        ax.scatter([TOPK + 0.35], [y], color=COLORS[name], s=34, clip_on=False, zorder=4)
        ax.text(TOPK + 0.6, y, f"{curves[name][-1]:.2f}  {name}", color=INK, fontsize=9, va="center")
    ax.set_xticks(ks)
    ax.set_xlim(0.7, 17)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Documents returned (k)", color=MUTED, fontsize=9)
    ax.set_ylabel("Share of headlines whose story is in the top k", color=MUTED, fontsize=9)
    style(ax)
    ax.set_title("What the retriever misses, the generator can never use", loc="left", fontsize=11, color=INK, pad=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_cost(tab, path):
    """One line per retriever: what it finds, what it costs to run and to hold."""
    t = tab.sort_values("recall@5")
    fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=200)
    y = np.arange(len(t))
    ax.barh(y, t["recall@5"], color=[COLORS[n] for n in t.retriever], height=0.6)
    for yy, (_, r) in zip(y, t.iterrows()):
        ax.text(r["recall@5"] + 0.012, yy,
                f"{r['recall@5']:.2f}      {r['median latency (ms)']:.0f} ms      "
                f"{r['index size (MB)']:.0f} MB",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(t.retriever, color=INK, fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("recall@5, then median time per query and size of the index",
                  color=MUTED, fontsize=9)
    style(ax)
    ax.yaxis.grid(False)
    ax.set_title("The cheapest index is also the best one here", loc="left",
                 fontsize=11, color=INK, pad=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_failures(df, path):
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6), dpi=200)
    bins = [0, 0.2, 0.35, 0.5, 0.7, 1.01]
    lab = ["<20%", "20–35%", "35–50%", "50–70%", ">70%"]
    b = pd.cut(df.overlap, bins, labels=lab, right=False)
    g = df.groupby(b, observed=True).agg(r=("found5", "mean"), n=("found5", "size"))
    ax = axes[0]
    ax.bar(range(len(g)), g.r, color=["#f47230" if i == 0 else "#9db7c4" for i in range(len(g))], width=0.62)
    for i, (v, n) in enumerate(zip(g.r, g.n)):
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
        inside = v >= 0.14
        ax.text(i, 0.03 if inside else v + 0.075, f"n={n}", ha="center", fontsize=7.5,
                color="white" if inside else MUTED)
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels(g.index, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Headline words that also appear in the story", color=MUTED, fontsize=9)
    ax.set_ylabel("recall@5", color=MUTED, fontsize=9)
    ax.set_title("When the words do not match, retrieval fails", loc="left", fontsize=10.5, color=INK, pad=8)
    style(ax)
    ax = axes[1]
    g2 = df.groupby(df.hl_words.clip(3, 11), observed=True).agg(r=("found5", "mean"), n=("found5", "size"))
    ax.plot(g2.index, g2.r, color="#257de0", linewidth=2, marker="o", markersize=5, markeredgecolor="white")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Words in the headline (11 means 11 or more)", color=MUTED, fontsize=9)
    ax.set_ylabel("recall@5", color=MUTED, fontsize=9)
    ax.set_title("Headline length barely matters", loc="left", fontsize=10.5, color=INK, pad=8)
    style(ax)
    ax = axes[2]
    lab3 = ["<5%", "5–10%", "10–20%", "20–30%", ">30%"]
    b3 = pd.cut(df.digit_share, [0, .05, .1, .2, .3, 1.01], labels=lab3, right=False)
    g3 = df.groupby(b3, observed=True).agg(r=("found5", "mean"), n=("found5", "size"))
    ax.bar(range(len(g3)), g3.r, color=["#9db7c4" if i < len(g3) - 2 else "#f47230" for i in range(len(g3))], width=0.62)
    for i, (v, n) in enumerate(zip(g3.r, g3.n)):
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
        inside = v >= 0.14
        ax.text(i, 0.03 if inside else v + 0.075, f"n={n}", ha="center", fontsize=7.5,
                color="white" if inside else MUTED)
    ax.set_xticks(range(len(g3)))
    ax.set_xticklabels(g3.index, fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Share of the story that is numbers", color=MUTED, fontsize=9)
    ax.set_ylabel("recall@5", color=MUTED, fontsize=9)
    ax.set_title("Earnings tables are almost unreachable", loc="left", fontsize=10.5, color=INK, pad=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    d = pd.read_csv(ROOT / "data" / "reuters_headlines.csv")
    rng = np.random.default_rng(SEED)
    docs = d.body.tolist()
    qi = rng.permutation(len(d))[:N_QUERIES]
    queries = d.headline.iloc[qi].tolist()
    gold = np.asarray(qi)
    print(f"{len(d)} stories, {len(queries)} headlines used as queries")

    retrievers = [Bm25(), Tfidf(), Tfidf(svd=SVD_DIMS)]
    rows, curves, ranked_all = [], {}, {}
    for r in retrievers:
        t0 = time.perf_counter()
        r.fit(docs)
        build = time.perf_counter() - t0
        ranked = r.rank_many(queries, TOPK)
        ranked_all[r.name] = ranked
        q, _ = quality(ranked, gold)
        med, p95 = latency_ms(r, queries[:N_LATENCY])
        hit = ranked == gold[:, None]
        pos = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)
        curves[r.name] = [float(((pos > 0) & (pos <= k)).mean()) for k in range(1, TOPK + 1)]
        rows.append({"retriever": r.name, **q, "median latency (ms)": med, "p95 latency (ms)": p95,
                     "index build (s)": build, "index size (MB)": index_size_mb(r)})
        print(f"  {r.name:20s} recall@5 {q['recall@5']:.3f}  mrr {q['mrr@10']:.3f}  {med:.1f} ms")

    by_name = {r["retriever"]: r for r in rows}
    for label, parts in (("Hybrid (BM25 + LSA)", ["BM25", f"LSA (SVD {SVD_DIMS})"]),
                         ("Hybrid (BM25 + TF-IDF)", ["BM25", "TF-IDF"])):
        fused = rrf([ranked_all[p] for p in parts], TOPK)
        q, pos = quality(fused, gold)
        curves[label] = [float(((pos > 0) & (pos <= k)).mean()) for k in range(1, TOPK + 1)]
        rows.append({"retriever": label, **q,
                     **{c: sum(by_name[p][c] for p in parts) for c in
                        ("median latency (ms)", "p95 latency (ms)", "index build (s)", "index size (MB)")}})
        print(f"  {label:22s} recall@5 {q['recall@5']:.3f}  mrr {q['mrr@10']:.3f}")

    # the rest of the study uses the best single retriever
    best_name = max(((r["retriever"], r["recall@5"]) for r in rows), key=lambda kv: kv[1])[0]
    best = ranked_all[best_name] if best_name in ranked_all else fused
    print(f"\nBest retriever: {best_name}; the cost and failure study below uses it")
    tab = pd.DataFrame(rows).round(3)
    tab.to_csv(ROOT / "output" / "retrievers.csv", index=False)
    pd.DataFrame(curves, index=pd.RangeIndex(1, TOPK + 1, name="k")).round(4).to_csv(
        ROOT / "output" / "recall_curves.csv")

    # what each extra document costs in context
    lengths = d.body.str.split().str.len().to_numpy()
    cost = pd.DataFrame([{"k": k, "recall": round(curves[best_name][k - 1], 3),
                          "mean words sent to the model": round(float(lengths[best[:, :k]].sum(axis=1).mean()), 1)}
                         for k in (1, 3, 5, 10)])
    cost.to_csv(ROOT / "output" / "context_cost.csv", index=False)

    # where it fails, using the hybrid
    hit = best == gold[:, None]
    pos = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0)
    body_sets = [set(words(b)) for b in d.body.iloc[qi]]
    overlap = np.array([len(set(words(q)) & b) / max(len(set(words(q))), 1) for q, b in zip(queries, body_sets)])
    digit_share = np.array([sum(t.isdigit() for t in words(b)) / max(len(words(b)), 1)
                            for b in d.body.iloc[qi]])
    fail = pd.DataFrame({"headline": queries, "hl_words": [len(words(q)) for q in queries],
                         "overlap": overlap, "digit_share": digit_share, "rank": pos,
                         "found5": ((pos > 0) & (pos <= 5)).astype(int)})
    fail.to_csv(ROOT / "output" / "per_query.csv", index=False)

    fig_recall(curves, ROOT / "figures" / "recall.png")
    fig_cost(tab, ROOT / "figures" / "quality_vs_cost.png")
    fig_failures(fail, ROOT / "figures" / "failures.png")

    print("\n", tab.to_string(index=False))
    print("\nContext cost of k\n", cost.to_string(index=False))
    print("\nrecall@5 by word overlap")
    print(fail.groupby(pd.cut(fail.overlap, [0, .2, .35, .5, .7, 1.01], right=False), observed=True)
          .agg(recall5=("found5", "mean"), n=("found5", "size")).round(3).to_string())
    print("\nrecall@5 by share of the story that is numbers")
    print(fail.groupby(pd.cut(fail.digit_share, [0, .05, .1, .2, .3, 1.01], right=False), observed=True)
          .agg(recall5=("found5", "mean"), n=("found5", "size")).round(3).to_string())
    prose = fail[fail.digit_share < 0.3]
    print(f"\nExcluding the {len(fail) - len(prose)} numeric stories, recall@5 is "
          f"{prose.found5.mean():.3f} on the remaining {len(prose)}")
    miss = fail[fail["rank"] == 0]
    print(f"\nNot found at all: {len(miss)} of {len(fail)}; "
          f"median share of numbers in their story {miss.digit_share.median():.2f} "
          f"against {fail[fail['rank'] > 0].digit_share.median():.2f} for the rest")
    print("\nWorst 5 headlines (not found at all):")
    print(fail[fail["rank"] == 0].nsmallest(5, "overlap")[["headline", "hl_words", "overlap"]].to_string(index=False))
