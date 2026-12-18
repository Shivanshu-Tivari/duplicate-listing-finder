"""CLI entrypoint for the Duplicate Listing Finder service.

Reads product listings from CSV, runs hybrid entity resolution and deterministic
grouping, writes mandatory and diagnostic output files, and prints a summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import pandas as pd

from matcher import MatcherConfig, MatchingResult, ProductMatcher

BASE_DIR = Path(__file__).resolve().parent


def resolve_input_path(input_arg: Optional[str]) -> Path:
    """Resolve input CSV path from CWD or project directory."""
    if input_arg is None:
        cwd_candidate = Path.cwd() / "listings.csv"
        if cwd_candidate.exists():
            return cwd_candidate
        return BASE_DIR / "listings.csv"

    p = Path(input_arg)
    if p.exists():
        return p
    rel_to_base = BASE_DIR / input_arg
    if rel_to_base.exists():
        return rel_to_base
    return p


def write_outputs(result: MatchingResult, output_dir: Path) -> dict[str, Path]:
    """Write groups.csv, report.json, group_details.csv, and review_candidates.csv."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Mandatory groups.csv: EXACTLY two columns (id, group_id), preserving input order
    groups_rows = [
        {"id": item.listing_id, "group_id": result.listing_to_group[item.listing_id]}
        for item in result.listings
    ]
    groups_path = output_dir / "groups.csv"
    pd.DataFrame(groups_rows, columns=["id", "group_id"]).to_csv(groups_path, index=False)

    # 2. report.json
    report_path = output_dir / "report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(result.report, f, indent=2)

    # 3. group_details.csv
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
    details_path = output_dir / "group_details.csv"
    pd.DataFrame(detail_rows).to_csv(details_path, index=False)

    # 4. review_candidates.csv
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
    review_path = output_dir / "review_candidates.csv"
    pd.DataFrame(review_rows, columns=review_cols).to_csv(review_path, index=False)

    return {
        "groups": groups_path,
        "report": report_path,
        "group_details": details_path,
        "review_candidates": review_path,
    }


def print_summary(result: MatchingResult, paths: dict[str, Path]) -> None:
    """Print a clean, readable execution summary to stdout."""
    r = result.report
    conf_counts = r["confidence_counts_matched_groups"]
    print("=" * 64)
    print("DUPLICATE LISTING FINDER - EXECUTION SUMMARY")
    print("=" * 64)
    print(f"Total listings processed          : {r['total_listings_processed']}")
    print(f"Total distinct products (groups)  : {r['total_distinct_products']}")
    print(f"Duplicate groups (size > 1)       : {r['duplicate_groups_count']}")
    print(f"Singleton groups (size == 1)      : {r['singleton_groups_count']}")
    print(f"Listings in duplicate groups      : {r['listings_in_duplicate_groups']}")
    print(f"Redundant listings (extra copies) : {r['redundant_listings']}")
    print(
        f"Avg confidence (matched groups)   : {r['average_confidence_matched_groups']:.4f} "
        "(heuristic score)"
    )
    print(
        f"Matched group confidence levels   : High={conf_counts['High']}, "
        f"Medium={conf_counts['Medium']}, Low={conf_counts['Low']}"
    )
    print(f"Ambiguous review candidates       : {r['ambiguous_matches_count']}")
    print(f"Blocked transitive merges         : {r['blocked_transitive_merges_count']}")
    print(f"Processing time                   : {r['processing_time_seconds']:.4f}s")
    print("-" * 64)
    print(f"Output groups.csv                 : {paths['groups']}")
    print(f"Output report.json                : {paths['report']}")
    print(f"Output group_details.csv          : {paths['group_details']}")
    print(f"Output review_candidates.csv      : {paths['review_candidates']}")
    print("=" * 64)


def run_pipeline(
    input_path: Path,
    output_dir: Path,
    config: Optional[MatcherConfig] = None,
) -> MatchingResult:
    """Load CSV, execute matching pipeline, and persist all output artifacts."""
    df = pd.read_csv(input_path, dtype={"id": str}, keep_default_na=True)
    raw_rows = df.to_dict(orient="records")
    matcher = ProductMatcher(config=config)
    result = matcher.match(raw_rows)
    paths = write_outputs(result, output_dir=output_dir)
    print_summary(result, paths)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Group duplicate marketplace product listings accurately."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input listings CSV file (default: listings.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(BASE_DIR),
        help="Directory to write output files (default: project root).",
    )
    parser.add_argument(
        "--match-threshold",
        type=float,
        default=0.80,
        help="Minimum composite similarity score to group two compatible listings.",
    )
    parser.add_argument(
        "--review-threshold",
        type=float,
        default=0.62,
        help="Minimum composite score to flag compatible unmatched pairs for review.",
    )
    parser.add_argument(
        "--separate-renewed",
        action="store_true",
        help="Treat renewed/refurbished condition as separate from new/unspecified.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = resolve_input_path(args.input)
    output_dir = Path(args.output_dir)
    config = MatcherConfig(
        match_threshold=args.match_threshold,
        review_threshold=args.review_threshold,
        separate_renewed=args.separate_renewed,
    )
    run_pipeline(input_path=input_path, output_dir=output_dir, config=config)


if __name__ == "__main__":
    main()
