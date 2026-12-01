"""CodeAlpha Data Analytics — Task 2: Exploratory Data Analysis.

Dataset: Amazon Alexa reviews (amazon_alexa.tsv), kept in this folder.
Run:  python eda.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent
CREAM, INK, RUST, MUTED = "#f7f4ef", "#1c1917", "#9a3412", "#78716c"

QUESTIONS = [
    "What is in this file: which variables, which types, and how many rows?",
    "Are star ratings spread out, or piled onto one score?",
    "Do low-star buyers write longer reviews than 5-star buyers?",
    "Is feedback a second opinion, or only a recode of rating?",
    "Is the sample spread across months and products, or dominated by one slice?",
    "Which rows would cause trouble in a later analysis?",
]


def style(ax, title):
    ax.set_facecolor(CREAM)
    ax.figure.patch.set_facecolor(CREAM)
    ax.set_title(title, loc="left", color=INK, fontsize=13, pad=10)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#d6d3d1")
    ax.grid(axis="y", color="#e7e5e4", linewidth=0.7)


def load():
    df = pd.read_csv(OUT / "amazon_alexa.tsv", sep="\t")
    df["date"] = pd.to_datetime(df["date"], format="%d-%b-%y")
    df["variation"] = df["variation"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["text"] = df["verified_reviews"].fillna("").astype(str)
    df["blank"] = df["text"].str.strip().eq("")
    df["n_words"] = df["text"].str.findall(r"[A-Za-z']+").str.len()
    return df


def ptext(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def save_bar(path, labels, values, title, xlabel, horizontal=False):
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=140)
    if horizontal:
        ax.barh(labels, values, color=RUST, height=0.62)
        for y, v in enumerate(values):
            ax.text(v, y, f"  {v:,.0f}", va="center", color=INK, fontsize=8)
    else:
        ax.bar(labels, values, color=RUST, width=0.62)
        for x, v in enumerate(values):
            ax.text(x, v, f"{v:,.0f}", ha="center", va="bottom", color=INK, fontsize=8)
    style(ax, title)
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(path, dpi=140, facecolor=CREAM)
    plt.close()


def main():
    plt.rcParams["font.family"] = "Times New Roman"
    df = load()

    n = len(df)
    dtypes = {c: str(df[c].dtype) for c in ["rating", "date", "variation", "verified_reviews", "feedback"]}
    missing = {c: int(df[c].isna().sum()) for c in ["rating", "date", "variation", "verified_reviews", "feedback"]}
    rating_counts = df["rating"].value_counts().sort_index()
    month_counts = df.groupby(df["date"].dt.to_period("M")).size()
    var_counts = df["variation"].value_counts()
    blank_n = int(df["blank"].sum())
    dup_text = int(df.loc[~df["blank"], "text"].duplicated().sum())
    dup_rows = int(df.duplicated().sum())
    ct = pd.crosstab(df["rating"], df["feedback"])
    feedback_rule = {
        int(r): {int(f): int(ct.loc[r, f]) for f in ct.columns} for r in ct.index
    }

    low = df.loc[df["rating"] == 1, "n_words"]
    high = df.loc[df["rating"] == 5, "n_words"]
    t_stat, t_p = stats.ttest_ind(low, high, equal_var=False, alternative="greater")
    chi2, chi_p, chi_dof, _ = stats.chi2_contingency(ct)
    month_chi, month_p = stats.chisquare(month_counts.values)

    top_repeat = (
        df.loc[~df["blank"], "text"].value_counts().head(3)
    )
    small_sku = var_counts[var_counts < 30]

    save_bar(
        OUT / "01_rating_distribution.png",
        [str(i) for i in rating_counts.index],
        rating_counts.values,
        "Most reviews are 5 stars",
        "Star rating",
    )

    means = df.groupby("rating")["n_words"].mean()
    save_bar(
        OUT / "02_review_length_by_stars.png",
        [str(i) for i in means.index],
        means.values,
        "1-star reviews use more words than 5-star reviews",
        "Star rating",
    )

    save_bar(
        OUT / "03_reviews_by_month.png",
        [p.strftime("%b %Y") for p in month_counts.index],
        month_counts.values,
        "July supplies almost the whole sample",
        "Month",
    )

    issues = {
        "Blank review text": blank_n,
        "Repeated review text": dup_text,
        "Fully duplicate rows": dup_rows,
        "Reviews of products with n < 30": int(small_sku.sum()),
    }
    save_bar(
        OUT / "04_data_issues.png",
        list(issues),
        list(issues.values()),
        "Rows that need a decision before modelling",
        "Count",
        horizontal=True,
    )

    share5 = float((df["rating"] == 5).mean())
    july = float((df["date"].dt.month == 7).mean())
    biggest = var_counts.index[0]
    lines = [
        "CODEALPHA DATA ANALYTICS",
        "TASK 2 — EXPLORATORY DATA ANALYSIS",
        "Dataset: Amazon Alexa customer reviews (amazon_alexa.tsv)",
        f"Rows: {n:,}    Columns: rating, date, variation, verified_reviews, feedback",
        "",
        "1. Questions asked before looking at the results",
    ]
    lines += [f"   {i}. {q}" for i, q in enumerate(QUESTIONS, 1)]
    lines += [
        "",
        "2. Data structure",
        f"   Shape: {n:,} reviews, 5 original columns, dates from "
        f"{df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y}.",
        "   Variables and types:",
        "   - rating: integer stars, 1 to 5 (int64)",
        "   - date: review date, read as text then parsed to datetime",
        f"   - variation: product name / colour, {df['variation'].nunique()} levels (text)",
        "   - verified_reviews: free text of the review",
        "   - feedback: integer 0 or 1",
        "   Stored dtypes after loading: " + ", ".join(f"{k}={v}" for k, v in dtypes.items()),
        "   Missing values in the raw columns: " + ", ".join(f"{k}={v}" for k, v in missing.items()),
        "",
        "3. Trends, patterns, and anomalies",
        f"   - {share5:.1%} of reviews are 5 stars. 1-star is {int(rating_counts.get(1, 0)):,} "
        f"and 2-star is {int(rating_counts.get(2, 0)):,}. The rating is not a balanced scale.",
        f"   - Mean length is {low.mean():.1f} words at 1 star and {high.mean():.1f} words at 5 stars. "
        "Unhappy buyers write more.",
        f"   - {july:.1%} of rows fall in July 2018. May and June are thin. Any 'trend' is mostly one month.",
        f"   - {biggest} is the largest product slice ({int(var_counts.iloc[0]):,} reviews, "
        f"{var_counts.iloc[0] / n:.1%} of the file). Oak Finish and Walnut Finish have "
        f"{int(small_sku.get('Oak Finish', 0)):,} and {int(small_sku.get('Walnut Finish', 0)):,} reviews, "
        "too few to rank.",
        "   - Short praise is repeated. The three most common non-blank texts:",
    ]
    for text, count in top_repeat.items():
        snippet = text.replace("\n", " ")
        if len(snippet) > 80:
            snippet = snippet[:77] + "..."
        lines.append(f"     {count:,} times — {snippet}")
    lines += [
        "",
        "4. Hypotheses",
        "   H1. 1-star reviews are longer, in words, than 5-star reviews.",
        f"   Welch t-test, one-sided: t = {t_stat:.2f}, {ptext(t_p)}, "
        f"n1 = {len(low):,}, n5 = {len(high):,}.",
        "   Result: " + ("the longer 1-star reviews are not a chance gap. H1 stands." if t_p < 0.05 else "the gap is not strong enough to keep H1."),
        "   H2. feedback is independent of rating.",
        "   Counts of feedback inside each star rating:",
    ]
    for rating, cells in feedback_rule.items():
        lines.append("   rating " + str(rating) + ": " + ", ".join(f"feedback {k} = {v}" for k, v in cells.items()))
    lines += [
        f"   Chi-square test: chi2 = {chi2:.1f}, df = {chi_dof}, {ptext(chi_p)}.",
        "   Result: reject independence. In this file, feedback is 0 for 1 and 2 stars "
        "and 1 for 3, 4, and 5 stars. It is a recode of rating, not a new measurement.",
        "   H3. Reviews are spread evenly across the months that appear.",
        f"   Chi-square goodness of fit: chi2 = {month_chi:.1f}, {ptext(month_p)}.",
        "   Month counts: " + ", ".join(f"{p.strftime('%b %Y')}={int(c)}" for p, c in month_counts.items()),
        "   Result: reject an even spread. July dominates.",
        "",
        "5. Data issues to fix before further analysis",
        f"   - Blank review text: {blank_n:,} rows. They have a rating but no words.",
        f"   - Repeated review text: {dup_text:,} extra copies. Some are real short lines like "
        "'Love it', so do not delete every duplicate without reading it.",
        f"   - Fully duplicate rows: {dup_rows:,}.",
        "   - feedback must not be used as a second target. It copies the star rating.",
        "   - Oak Finish and Walnut Finish are too small for product comparisons.",
        "   - The date range is short and July-heavy, so a time trend is not a full season.",
        "",
        "Charts saved in this folder:",
        "   01_rating_distribution.png",
        "   02_review_length_by_stars.png",
        "   03_reviews_by_month.png",
        "   04_data_issues.png",
    ]
    report = "\n".join(lines) + "\n"
    (OUT / "FINDINGS.txt").write_text(report, encoding="utf-8")
    (OUT / "eda_stats.json").write_text(
        json.dumps(
            {
                "n": n,
                "share_5star": share5,
                "july_share": july,
                "mean_words_1star": float(low.mean()),
                "mean_words_5star": float(high.mean()),
                "welch_t": float(t_stat),
                "welch_p": float(t_p),
                "chi2_feedback": float(chi2),
                "chi2_feedback_p": float(chi_p),
                "chi2_month": float(month_chi),
                "chi2_month_p": float(month_p),
                "blank": blank_n,
                "dup_text": dup_text,
                "dup_rows": dup_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(report)


if __name__ == "__main__":
    main()
