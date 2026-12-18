"""Lightweight Streamlit dashboard for the Duplicate Listing Finder.

Reuses the existing ProductMatcher and MatcherConfig without altering
matching logic or mandatory CLI output formats.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from matcher import MatcherConfig, MatchingResult, ProductMatcher

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BASE_DIR / "listings.csv"
REQUIRED_COLUMNS = {"id", "brand", "category", "title"}


def build_dataframes(result: MatchingResult) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert MatchingResult into tabular DataFrames for display and CSV export."""
    groups_df = pd.DataFrame(
        [
            {"id": item.listing_id, "group_id": result.listing_to_group[item.listing_id]}
            for item in result.listings
        ],
        columns=["id", "group_id"],
    )

    detail_rows = []
    for item in result.listings:
        gid = result.listing_to_group[item.listing_id]
        grp = result.group_by_id[gid]
        detail_rows.append(
            {
                "id": item.listing_id,
                "seller": item.seller,
                "brand": item.raw_brand,
                "category": item.raw_category,
                "title": item.raw_title,
                "details": item.raw_details,
                "price": item.price,
                "condition": item.attributes.condition,
                "group_id": gid,
                "group_size": len(grp.listing_ids),
                "normalized_product_identity": grp.normalized_identity,
                "confidence_score": grp.confidence_score,
                "confidence_level": grp.confidence_level,
                "matching_explanation": grp.explanation,
            }
        )
    details_df = pd.DataFrame(detail_rows)

    group_summary_df = pd.DataFrame(
        [
            {
                "group_id": grp.group_id,
                "group_size": len(grp.listing_ids),
                "normalized_product_identity": grp.normalized_identity,
                "confidence_score": grp.confidence_score,
                "confidence_level": grp.confidence_level,
                "has_mixed_condition": grp.has_mixed_condition,
                "listing_ids": ", ".join(grp.listing_ids),
                "explanation": grp.explanation,
            }
            for grp in result.groups
        ]
    )

    review_cols = [
        "id_a",
        "id_b",
        "composite_score",
        "token_sim",
        "ngram_sim",
        "model_sim",
        "spec_sim",
        "is_match",
        "confidence_level",
        "matching_attributes",
        "conflicting_attributes",
        "uncertainty_reason",
    ]
    review_rows = [
        {
            "id_a": rv.id_a,
            "id_b": rv.id_b,
            "composite_score": rv.composite_score,
            "token_sim": rv.token_sim,
            "ngram_sim": rv.ngram_sim,
            "model_sim": rv.model_sim,
            "spec_sim": rv.spec_sim,
            "is_match": rv.is_match,
            "confidence_level": rv.confidence_level,
            "matching_attributes": "; ".join(rv.matching_attributes),
            "conflicting_attributes": "; ".join(rv.conflicting_attributes),
            "uncertainty_reason": rv.uncertainty_reason,
        }
        for rv in result.review_candidates
    ]
    review_df = pd.DataFrame(review_rows, columns=review_cols)
    return groups_df, group_summary_df, details_df, review_df


def run_matching(df: pd.DataFrame, config: MatcherConfig) -> MatchingResult:
    """Execute the existing ProductMatcher on an input DataFrame."""
    raw_rows = df.to_dict(orient="records")
    matcher = ProductMatcher(config=config)
    return matcher.match(raw_rows)


def main() -> None:
    st.set_page_config(
        page_title="Duplicate Listing Finder",
        page_icon="🔍",
        layout="wide",
    )

    st.title("Duplicate Listing Finder")
    st.caption(
        "Explainable hybrid entity resolution for marketplace product listings "
        "(RapidFuzz + TF-IDF character n-grams + strict attribute conflict guards)."
    )

    with st.sidebar:
        st.header("Dataset & Configuration")
        data_source = st.radio(
            "Input source",
            options=["Existing listings.csv", "Upload custom CSV"],
            index=0,
        )

        uploaded_file = None
        if data_source == "Upload custom CSV":
            uploaded_file = st.file_uploader("Upload listings CSV", type=["csv"])

        st.divider()
        st.subheader("Matcher Thresholds")
        match_threshold = st.slider(
            "Match threshold",
            min_value=0.50,
            max_value=0.98,
            value=0.80,
            step=0.01,
            help="Minimum composite similarity score to group compatible listings.",
        )
        review_threshold = st.slider(
            "Review threshold",
            min_value=0.40,
            max_value=0.90,
            value=0.62,
            step=0.01,
            help="Minimum composite score to flag compatible unmatched pairs for review.",
        )
        separate_renewed = st.checkbox(
            "Keep renewed/refurbished separate",
            value=False,
            help="Treat renewed/refurbished condition as distinct from new/unspecified.",
        )

    # Load selected dataset
    input_df: pd.DataFrame | None = None
    source_label = ""
    if data_source == "Existing listings.csv":
        if DEFAULT_DATASET_PATH.exists():
            input_df = pd.read_csv(DEFAULT_DATASET_PATH, dtype={"id": str}, keep_default_na=True)
            source_label = str(DEFAULT_DATASET_PATH.name)
        else:
            st.error(f"Default dataset not found at {DEFAULT_DATASET_PATH}")
    else:
        if uploaded_file is not None:
            input_df = pd.read_csv(uploaded_file, dtype={"id": str}, keep_default_na=True)
            source_label = uploaded_file.name
        else:
            st.info("Upload a CSV file from the sidebar or switch to the existing listings.csv dataset.")

    if input_df is None:
        return

    missing_cols = REQUIRED_COLUMNS - set(input_df.columns)
    if missing_cols:
        st.error(f"Input CSV is missing required column(s): {', '.join(sorted(missing_cols))}")
        return

    col_info, col_btn = st.columns([3, 1])
    with col_info:
        st.markdown(
            f"**Loaded dataset:** `{source_label}` — **{len(input_df)}** listings, "
            f"**{input_df['brand'].nunique()}** brands, **{input_df['category'].nunique()}** categories."
        )
    with col_btn:
        run_clicked = st.button("Run Duplicate Detection", type="primary", width="stretch")

    with st.expander("Preview input dataset (first 20 rows)", expanded=False):
        st.dataframe(input_df.head(20), width="stretch")

    if run_clicked:
        config = MatcherConfig(
            match_threshold=match_threshold,
            review_threshold=review_threshold,
            separate_renewed=separate_renewed,
        )
        with st.spinner("Running preprocessing, attribute extraction, and hybrid grouping..."):
            result = run_matching(input_df, config)
            groups_df, group_summary_df, details_df, review_df = build_dataframes(result)
            st.session_state["dlf_result"] = {
                "result": result,
                "groups_df": groups_df,
                "group_summary_df": group_summary_df,
                "details_df": details_df,
                "review_df": review_df,
                "source_label": source_label,
            }

    state = st.session_state.get("dlf_result")
    if state is None:
        st.info("Click **Run Duplicate Detection** to group listings and inspect results.")
        return

    result: MatchingResult = state["result"]
    groups_df: pd.DataFrame = state["groups_df"]
    group_summary_df: pd.DataFrame = state["group_summary_df"]
    details_df: pd.DataFrame = state["details_df"]
    review_df: pd.DataFrame = state["review_df"]
    report = result.report
    conf_counts = report["confidence_counts_matched_groups"]

    # Summary Metrics
    st.subheader("Summary Metrics")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Listings Processed", report["total_listings_processed"])
    m2.metric("Distinct Products", report["total_distinct_products"])
    m3.metric("Duplicate Groups", report["duplicate_groups_count"])
    m4.metric("Singleton Groups", report["singleton_groups_count"])
    m5.metric("Redundant Listings", report["redundant_listings"])
    m6.metric("Avg Confidence", f"{report['average_confidence_matched_groups']:.4f}")

    st.caption(
        f"Matched-group heuristic confidence distribution: **High** = {conf_counts['High']}, "
        f"**Medium** = {conf_counts['Medium']}, **Low** = {conf_counts['Low']} | "
        f"**Ambiguous review candidates:** {report['ambiguous_matches_count']} | "
        f"**Processing time:** {report['processing_time_seconds']:.4f}s. "
        f"({report['confidence_note']})"
    )

    tab_groups, tab_listings, tab_confidence, tab_review, tab_download = st.tabs(
        [
            "Duplicate Groups",
            "Searchable Listings",
            "Confidence Scores",
            "Review Candidates",
            "Export Results",
        ]
    )

    with tab_groups:
        f1, f2, f3 = st.columns([2, 1, 1])
        with f1:
            group_query = st.text_input(
                "Search groups (by group ID, listing ID, product identity, or explanation)",
                value="",
                key="group_search",
            ).strip().lower()
        with f2:
            group_type = st.selectbox(
                "Group type",
                options=["Duplicate groups only (size > 1)", "All groups", "Singletons only (size == 1)"],
                index=0,
            )
        with f3:
            conf_filter = st.multiselect(
                "Confidence level",
                options=["High", "Medium", "Low"],
                default=["High", "Medium", "Low"],
            )

        filtered_groups = group_summary_df.copy()
        if group_type == "Duplicate groups only (size > 1)":
            filtered_groups = filtered_groups[filtered_groups["group_size"] > 1]
        elif group_type == "Singletons only (size == 1)":
            filtered_groups = filtered_groups[filtered_groups["group_size"] == 1]

        if conf_filter:
            filtered_groups = filtered_groups[filtered_groups["confidence_level"].isin(conf_filter)]

        if group_query:
            mask = (
                filtered_groups["group_id"].str.lower().str.contains(group_query, na=False)
                | filtered_groups["normalized_product_identity"].str.lower().str.contains(group_query, na=False)
                | filtered_groups["listing_ids"].str.lower().str.contains(group_query, na=False)
                | filtered_groups["explanation"].str.lower().str.contains(group_query, na=False)
            )
            filtered_groups = filtered_groups[mask]

        st.write(f"Showing **{len(filtered_groups)}** groups")
        st.dataframe(filtered_groups, width="stretch", height=420)

        # Inspect individual group members
        if not filtered_groups.empty:
            selected_gid = st.selectbox(
                "Inspect members of group",
                options=filtered_groups["group_id"].tolist(),
            )
            members_view = details_df[details_df["group_id"] == selected_gid]
            st.dataframe(members_view, width="stretch")

    with tab_listings:
        s1, s2, s3 = st.columns([2, 1, 1])
        with s1:
            listing_query = st.text_input(
                "Search listings (ID, group ID, title, details, seller, or identity)",
                value="",
                key="listing_search",
            ).strip().lower()
        with s2:
            brands = sorted(details_df["brand"].dropna().unique().tolist())
            selected_brands = st.multiselect("Filter by brand", options=brands, default=[])
        with s3:
            categories = sorted(details_df["category"].dropna().unique().tolist())
            selected_categories = st.multiselect("Filter by category", options=categories, default=[])

        filtered_details = details_df.copy()
        if selected_brands:
            filtered_details = filtered_details[filtered_details["brand"].isin(selected_brands)]
        if selected_categories:
            filtered_details = filtered_details[filtered_details["category"].isin(selected_categories)]
        if listing_query:
            lmask = (
                filtered_details["id"].astype(str).str.lower().str.contains(listing_query, na=False)
                | filtered_details["group_id"].astype(str).str.lower().str.contains(listing_query, na=False)
                | filtered_details["title"].astype(str).str.lower().str.contains(listing_query, na=False)
                | filtered_details["details"].astype(str).str.lower().str.contains(listing_query, na=False)
                | filtered_details["seller"].astype(str).str.lower().str.contains(listing_query, na=False)
                | filtered_details["normalized_product_identity"].astype(str).str.lower().str.contains(listing_query, na=False)
            )
            filtered_details = filtered_details[lmask]

        st.write(f"Showing **{len(filtered_details)}** of **{len(details_df)}** listings")
        st.dataframe(filtered_details, width="stretch", height=480)

    with tab_confidence:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Matched Group Confidence Distribution**")
            conf_chart_df = pd.DataFrame(
                {
                    "Confidence Level": ["High", "Medium", "Low"],
                    "Groups": [conf_counts["High"], conf_counts["Medium"], conf_counts["Low"]],
                }
            ).set_index("Confidence Level")
            st.bar_chart(conf_chart_df)

        with c2:
            st.markdown("**Brand-Level Consolidation Summary**")
            brand_summary = (
                details_df.groupby("brand", as_index=False)
                .agg(
                    total_listings=("id", "count"),
                    distinct_products=("group_id", "nunique"),
                    avg_confidence=("confidence_score", "mean"),
                )
                .sort_values("total_listings", ascending=False)
            )
            brand_summary["redundant_listings"] = (
                brand_summary["total_listings"] - brand_summary["distinct_products"]
            )
            brand_summary["avg_confidence"] = brand_summary["avg_confidence"].round(4)
            st.dataframe(brand_summary, width="stretch")

    with tab_review:
        review_query = st.text_input(
            "Search review candidates (listing ID, attributes, or uncertainty reason)",
            value="",
            key="review_search",
        ).strip().lower()

        filtered_review = review_df.copy()
        if review_query and not filtered_review.empty:
            rmask = (
                filtered_review["id_a"].astype(str).str.lower().str.contains(review_query, na=False)
                | filtered_review["id_b"].astype(str).str.lower().str.contains(review_query, na=False)
                | filtered_review["matching_attributes"].astype(str).str.lower().str.contains(review_query, na=False)
                | filtered_review["uncertainty_reason"].astype(str).str.lower().str.contains(review_query, na=False)
            )
            filtered_review = filtered_review[rmask]

        st.write(f"Showing **{len(filtered_review)}** review candidate pairs")
        st.dataframe(filtered_review, width="stretch", height=460)

    with tab_download:
        st.markdown("Download generated results directly as CSV or JSON:")
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.download_button(
                "Download groups.csv",
                data=groups_df.to_csv(index=False).encode("utf-8"),
                file_name="groups.csv",
                mime="text/csv",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Download group_details.csv",
                data=details_df.to_csv(index=False).encode("utf-8"),
                file_name="group_details.csv",
                mime="text/csv",
                width="stretch",
            )
        with d3:
            st.download_button(
                "Download review_candidates.csv",
                data=review_df.to_csv(index=False).encode("utf-8"),
                file_name="review_candidates.csv",
                mime="text/csv",
                width="stretch",
            )
        with d4:
            st.download_button(
                "Download report.json",
                data=json.dumps(report, indent=2).encode("utf-8"),
                file_name="report.json",
                mime="application/json",
                width="stretch",
            )


if __name__ == "__main__":
    main()
