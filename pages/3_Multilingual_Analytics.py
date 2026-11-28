"""Page 3 - multilingual sentiment dashboard (dataset or latest bulk analysis)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import settings
from src import data_exploration as eda
from src import ui
from src import visualization as viz

ui.setup_page("Multilingual Analytics", ":material/bar_chart:")
ui.page_intro("Multilingual Sentiment Dashboard", "Explore sentiment patterns, language coverage and review characteristics across the project dataset or your latest bulk analysis.", "DATA EXPLORATION / GLOBAL COVERAGE")


def _render_precomputed_corpus_analytics(summary: dict, eda_summary: dict) -> None:
    """Render full interactive corpus analytics from committed JSON summaries in cloud/lightweight mode."""
    st.caption(
        "Cloud / lightweight mode: displaying measured corpus analytics from `dataset_summary.json` and "
        "`eda_summary.json` (third-party review CSVs are git-ignored by license). Run a batch on the Bulk Review "
        "Analysis page to also explore live review-level charts here."
    )

    length_rows = eda_summary.get("length_statistics", [])
    shares = eda_summary.get("sentiment_share_by_language", {})
    per_lang_meta = summary.get("per_language", {})
    name_to_code = {settings.language_name(code): code for code in per_lang_meta}

    rows = []
    for item in length_rows:
        lname = item["language_name"]
        code = name_to_code.get(lname, "")
        n = int(item["reviews"])
        sh = shares.get(lname, {})
        neg = int(round(n * float(sh.get("negative", 0.0))))
        neu = int(round(n * float(sh.get("neutral", 0.0))))
        pos = max(0, n - neg - neu)
        rows.append({
            "code": code,
            "language_name": lname,
            "source": per_lang_meta.get(code, {}).get("source", ""),
            "reviews": n,
            "negative": neg,
            "neutral": neu,
            "positive": pos,
            "mean_chars": float(item["mean_chars"]),
            "median_chars": float(item["median_chars"]),
            "max_chars": int(item["max_chars"]),
            "mean_words": float(item["mean_words"]),
            "median_words": float(item["median_words"]),
        })

    lang_df = pd.DataFrame(rows)
    if lang_df.empty:
        st.warning("Pre-computed corpus summary files were not found. Run `python -m src.data_loader` and `python -m src.data_exploration`.")
        return

    all_langs = sorted(lang_df["language_name"].unique())
    picked = st.multiselect("Languages", all_langs, default=all_langs)
    filt = lang_df[lang_df["language_name"].isin(picked)].copy()
    if filt.empty:
        st.warning("Select at least one language.")
        return

    all_selected = len(picked) == len(all_langs)
    overview = eda_summary.get("overview", {})
    total_n = int(overview.get("total_reviews", filt["reviews"].sum())) if all_selected else int(filt["reviews"].sum())
    pos_n = int(overview.get("positive", filt["positive"].sum())) if all_selected else int(filt["positive"].sum())
    neg_n = int(overview.get("negative", filt["negative"].sum())) if all_selected else int(filt["negative"].sum())
    neu_n = int(overview.get("neutral", filt["neutral"].sum())) if all_selected else int(filt["neutral"].sum())
    avg_len = float((filt["mean_chars"] * filt["reviews"]).sum() / max(int(filt["reviews"].sum()), 1))

    st.markdown('<div class="ms-section-kicker">02 · DATASET SNAPSHOT</div>', unsafe_allow_html=True)
    k = st.columns(6)
    k[0].metric("Total reviews", f"{total_n:,}")
    k[1].metric("Positive", f"{pos_n:,}")
    k[2].metric("Negative", f"{neg_n:,}")
    k[3].metric("Neutral", f"{neu_n:,}")
    k[4].metric("Languages", len(filt))
    k[5].metric("Avg. length", f"{avg_len:.0f} chars")

    st.markdown('<div class="ms-section-kicker">03 · SENTIMENT & LANGUAGE PATTERNS</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        mix = pd.DataFrame({"sentiment": ["negative", "neutral", "positive"], "count": [neg_n, neu_n, pos_n]})
        fig_pie = px.pie(mix, names="sentiment", values="count", hole=0.45, color="sentiment",
                         color_discrete_map=viz.SENTIMENT_COLORS)
        fig_pie.update_traces(textinfo="percent+value", textposition="inside", insidetextorientation="horizontal",
                              marker=dict(line=dict(color="#ffffff", width=3)), sort=False,
                              hovertemplate="%{label}: %{value:,} reviews (%{percent})<extra></extra>")
        fig_pie.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center",
                                                           yanchor="top", font=dict(size=11)))
        st.plotly_chart(viz._layout(fig_pie, "Overall sentiment mix", height=360), width="stretch")
    with c2:
        vol = filt.sort_values("reviews", ascending=False)
        fig_vol = px.bar(vol, x="reviews", y="language_name", orientation="h", text="reviews",
                         color_discrete_sequence=["#4C78A8"])
        fig_vol.update_layout(yaxis=dict(autorange="reversed", tickfont=dict(size=11)),
                              xaxis_title="Number of reviews", yaxis_title=None, bargap=0.28)
        fig_vol.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0,
                              hovertemplate="%{y}: %{x:,} reviews<extra></extra>")
        st.plotly_chart(viz._layout(fig_vol, "Review volume by language", height=max(320, 32 * len(vol) + 100)),
                        width="stretch")
        capped = int((filt["reviews"] == 3000).sum())
        if capped:
            st.caption(f"Sampling note: {capped} selected language group(s) contain exactly 3,000 reviews, matching the dataset's per-language sampling cap.")

    normalize = st.toggle("Show sentiment by language as percentages", value=True)
    comp_df = filt.set_index("language_name")[["negative", "neutral", "positive"]].copy()
    if normalize:
        comp_df = comp_df.div(comp_df.sum(axis=1), axis=0)
    long = comp_df.reset_index().melt(id_vars="language_name", var_name="sentiment", value_name="value")
    fig_stack = px.bar(long, y="language_name", x="value", color="sentiment", orientation="h",
                       color_discrete_map=viz.SENTIMENT_COLORS, category_orders={"sentiment": settings.LABELS},
                       text=long["value"].map(lambda v: f"{v:.0%}" if normalize else f"{int(v)}"))
    fig_stack.update_layout(barmode="stack", xaxis_title="Share of reviews" if normalize else "Number of reviews",
                            yaxis_title=None, xaxis_tickformat=".0%" if normalize else None,
                            yaxis=dict(autorange="reversed", tickfont=dict(size=11)), bargap=0.24)
    st.plotly_chart(viz._layout(fig_stack, "Sentiment composition by language", height=max(340, 36 * len(filt) + 110)),
                    width="stretch")

    pvn = filt.assign(net=filt["positive"] - filt["negative"]).sort_values("net")
    fig_pvn = go.Figure()
    fig_pvn.add_bar(name="Negative", y=pvn["language_name"], x=-pvn["negative"], orientation="h",
                    marker_color=viz.SENTIMENT_COLORS["negative"], customdata=pvn["negative"],
                    hovertemplate="%{y}: %{customdata:,} negative reviews<extra></extra>")
    fig_pvn.add_bar(name="Positive", y=pvn["language_name"], x=pvn["positive"], orientation="h",
                    marker_color=viz.SENTIMENT_COLORS["positive"],
                    hovertemplate="%{y}: %{x:,} positive reviews<extra></extra>")
    fig_pvn.update_layout(barmode="relative", xaxis_title="Reviews  ·  negative ← 0 → positive",
                          yaxis_title=None, yaxis=dict(autorange="reversed", tickfont=dict(size=11)),
                          xaxis=dict(tickformat=",d", zeroline=True, zerolinewidth=2, zerolinecolor="#8796ad"),
                          bargap=0.25)
    st.plotly_chart(viz._layout(fig_pvn, "Positive and negative review volume by language",
                                height=max(360, 34 * len(pvn) + 110)), width="stretch")

    st.markdown('<div class="ms-section-kicker">04 · REVIEW CHARACTERISTICS</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.05, 1], gap="large")
    with c1:
        len_sorted = filt.sort_values("median_chars", ascending=False)
        fig_len = go.Figure()
        fig_len.add_bar(name="Median chars", x=len_sorted["language_name"], y=len_sorted["median_chars"],
                        marker_color="#4169F5")
        fig_len.add_bar(name="Mean chars", x=len_sorted["language_name"], y=len_sorted["mean_chars"],
                        marker_color="#9ECAE9")
        fig_len.update_layout(barmode="group", xaxis_title=None, yaxis_title="Characters")
        st.plotly_chart(viz._layout(fig_len, "Mean vs. median review length by language", height=370), width="stretch")
    with c2:
        hist_img = settings.FIGURES_DIR / "review_length_distribution.png"
        if hist_img.exists():
            st.image(str(hist_img), caption="Measured corpus review length distribution (28,152 reviews).", use_container_width=True)
        else:
            st.dataframe(filt[["language_name", "mean_chars", "median_chars", "max_chars", "mean_words", "median_words"]],
                         hide_index=True, width="stretch")

    st.markdown('<div class="ms-section-kicker">05 · MODEL PERFORMANCE</div>', unsafe_allow_html=True)
    st.subheader("Model performance comparison")
    comp = ui.cached_comparison()
    if comp.empty:
        st.info("Run `python -m src.evaluation` to add test-set model performance here.")
    else:
        st.plotly_chart(viz.model_comparison_chart(comp), width="stretch")

    st.divider()
    st.markdown('<div class="ms-section-kicker">06 · DATASET REFERENCE</div>', unsafe_allow_html=True)
    st.subheader("Dataset statistics")
    tab1, tab2, tab3, tab4 = st.tabs(["Reviews per language", "Length statistics", "Cleaning log", "Train/val/test split"])
    with tab1:
        ref = filt[["language_name", "code", "source", "negative", "neutral", "positive", "reviews"]].rename(
            columns={"language_name": "Language", "code": "Code", "source": "Source", "reviews": "Total"}
        )
        st.dataframe(ref.sort_values("Total", ascending=False), hide_index=True, width="stretch")
    with tab2:
        st.dataframe(
            filt[["language_name", "reviews", "mean_chars", "median_chars", "max_chars", "mean_words", "median_words"]],
            hide_index=True, width="stretch",
        )
        st.caption("Words for Chinese/Japanese are counted as characters (no spaces between words).")
    with tab3:
        st.markdown("Rows removed while building the dataset (from `data/processed/dataset_summary.json`). "
                    "After sampling, the processed data contains no missing texts and no duplicates:")
        st.dataframe(eda.cleaning_report(summary), hide_index=True, width="stretch")
        if eda_summary.get("duplicates"):
            st.json(eda_summary["duplicates"])
    with tab4:
        splits = summary.get("split_sizes", {})
        split_df = pd.DataFrame([{"Split": k, "Reviews": v, "Share": v / max(sum(splits.values()), 1)} for k, v in splits.items()])
        st.dataframe(split_df.style.format({"Reviews": "{:,}", "Share": "{:.1%}"}), hide_index=True, width="stretch")
        st.caption("Stratified 70 / 15 / 15 split by language × sentiment (seed 42), verified zero overlap.")


st.markdown('<div class="ms-section-kicker">01 · FILTER YOUR ANALYSIS</div>', unsafe_allow_html=True)
sources = ["Project dataset (gold labels)"]
if "bulk_results" in st.session_state:
    sources.append("Latest bulk analysis (predicted labels)")
choice = st.radio("Data", sources, horizontal=True)

if choice.startswith("Project"):
    df = ui.cached_dataset_optional()
    if df is None:
        _render_precomputed_corpus_analytics(ui.cached_summary(), ui.cached_eda_summary())
        st.stop()
    splits = st.multiselect("Splits", ["train", "val", "test"], default=["train", "val", "test"])
    df = df[df["split"].isin(splits)]
    st.caption("Sentiment here is the dataset label (native label or mapped star rating), not a prediction.")
else:
    from src.bulk_analysis import prediction_columns
    res = st.session_state.bulk_results
    key = st.selectbox("Predictions from model", prediction_columns(res),
                       format_func=lambda k: settings.MODEL_DISPLAY_NAMES[k])
    df = res[res["analysis_status"] == "analysed"].copy()
    df["sentiment"] = df[f"{key}_sentiment"]
    df["length_chars"] = df["review_length_chars"]
    st.caption(f"File: {st.session_state.bulk_meta['file']}. Sentiment = model prediction.")

if df.empty:
    st.warning("No reviews to display.")
    st.stop()

langs = sorted(df["language_name"].dropna().unique())
picked = st.multiselect("Languages", langs, default=langs)
df = df[df["language_name"].isin(picked)]
if df.empty:
    st.warning("Select at least one language.")
    st.stop()

st.markdown('<div class="ms-section-kicker">02 · DATASET SNAPSHOT</div>', unsafe_allow_html=True)
counts = df["sentiment"].value_counts()
k = st.columns(6)
k[0].metric("Total reviews", f"{len(df):,}")
k[1].metric("Positive", f"{counts.get('positive', 0):,}")
k[2].metric("Negative", f"{counts.get('negative', 0):,}")
k[3].metric("Neutral", f"{counts.get('neutral', 0):,}")
k[4].metric("Languages", df["language_name"].nunique())
k[5].metric("Avg. length", f"{df['length_chars'].mean():.0f} chars")

st.markdown('<div class="ms-section-kicker">03 · SENTIMENT & LANGUAGE PATTERNS</div>', unsafe_allow_html=True)
c1, c2 = st.columns([1, 1.15], gap="large")
with c1:
    st.plotly_chart(viz.sentiment_distribution(df, title="Overall sentiment mix"), width="stretch")
with c2:
    st.plotly_chart(viz.language_distribution(df, title="Review volume by language"), width="stretch")
    capped = int((df["language_name"].value_counts() == 3000).sum())
    if capped:
        st.caption(f"Sampling note: {capped} selected language group(s) contain exactly 3,000 reviews, matching the dataset's per-language sampling cap.")

normalize = st.toggle("Show sentiment by language as percentages", value=True)
st.plotly_chart(viz.sentiment_by_language(df, normalize=normalize, title="Sentiment composition by language"),
                width="stretch")
st.plotly_chart(viz.positive_vs_negative(df, title="Positive and negative review volume by language"),
                width="stretch")

st.markdown('<div class="ms-section-kicker">04 · REVIEW CHARACTERISTICS</div>', unsafe_allow_html=True)
c1, c2 = st.columns([1.05, 1], gap="large")
with c1:
    st.plotly_chart(viz.length_distribution(df, title="Review length distribution"), width="stretch")
with c2:
    st.plotly_chart(viz.length_by_language_box(df, title="Review length by language"), width="stretch")

st.markdown('<div class="ms-section-kicker">05 · MODEL PERFORMANCE</div>', unsafe_allow_html=True)
st.subheader("Model performance comparison")
comp = ui.cached_comparison()
if comp.empty:
    st.info("Run `python -m src.evaluation` to add test-set model performance here.")
else:
    st.plotly_chart(viz.model_comparison_chart(comp), width="stretch")

if choice.startswith("Project"):
    st.divider()
    st.markdown('<div class="ms-section-kicker">06 · DATASET REFERENCE</div>', unsafe_allow_html=True)
    st.subheader("Dataset statistics")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Reviews per language", "Length statistics", "Cleaning log",
                                            "Train/val/test split", "Frequent terms"])
    with tab1:
        st.dataframe(eda.reviews_per_language(df), width="stretch")
        st.dataframe(eda.sentiment_share_by_language(df).style.format("{:.1%}"), width="stretch")
    with tab2:
        st.dataframe(eda.length_statistics(df), width="stretch")
        st.caption("Words for Chinese/Japanese are counted as characters (no spaces between words).")
    with tab3:
        summary = ui.cached_summary()
        st.markdown("Rows removed while building the dataset (from `data/processed/dataset_summary.json`). "
                    "After sampling, the processed data contains no missing texts and no duplicates:")
        st.dataframe(eda.cleaning_report(summary), hide_index=True, width="stretch")
        st.json(eda.duplicate_check(df))
        st.dataframe(eda.missing_values(df).T, width="stretch")
    with tab4:
        st.dataframe(eda.split_by_language(df), width="stretch")
    with tab5:
        code = st.selectbox("Language", sorted(df["language"].unique()), format_func=settings.language_name)
        st.caption("Stop words are removed only here, for display, and only for languages with an NLTK list. "
                   "They are not removed for modelling because lists contain negations such as 'not'/'nicht'.")
        st.dataframe(eda.top_terms_table(df, code), hide_index=True, width="stretch")
