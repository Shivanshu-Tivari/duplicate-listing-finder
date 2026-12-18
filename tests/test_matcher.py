"""Comprehensive automated tests for Duplicate Listing Finder."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import run_pipeline
from matcher import MatcherConfig, ProductMatcher
from preprocessing import preprocess_listing


def _make_listing(
    lid: str,
    brand: str,
    category: str,
    title: str,
    details: str = "",
    seller: str = "SellerA",
    price: float = 1000.0,
) -> dict:
    return {
        "id": lid,
        "seller": seller,
        "brand": brand,
        "category": category,
        "title": title,
        "details": details,
        "price": price,
    }


def test_identical_products_different_word_order():
    rows = [
        _make_listing("L-1", "Nexa", "Mobiles", "5G Smartphone Nexa P8 - 8GB 256GB | Black", seller="S1", price=18500),
        _make_listing("L-2", "Nexa", "Mobiles", "Nexa P8 Black 8GB RAM, 256GB Storage 5G Smartphone", seller="S2", price=19200),
    ]
    res = ProductMatcher().match(rows)
    assert res.listing_to_group["L-1"] == res.listing_to_group["L-2"]
    assert res.report["total_distinct_products"] == 1


def test_spelling_mistakes_recovered():
    rows = [
        _make_listing("L-1", "Hydra", "Home", "Hydra Steel 750ml Insulated Water Bottle (Silver)"),
        _make_listing("L-2", "Hydra", "Home", "Hydraa Steel 750ml Insulated Water Botle - Silver"),
        _make_listing("L-3", "Zentro", "Mobiles", "Zentro Z5 Graphite 6GB 128GB Smartphone"),
        _make_listing("L-4", "Zentro", "Mobiles", "Zentroa Z5 Graphite 6gb + 128gb Smartphoen"),
    ]
    res = ProductMatcher().match(rows)
    assert res.listing_to_group["L-1"] == res.listing_to_group["L-2"]
    assert res.listing_to_group["L-3"] == res.listing_to_group["L-4"]
    assert res.listing_to_group["L-1"] != res.listing_to_group["L-3"]


def test_promotional_text_removal():
    rows = [
        _make_listing("L-1", "Auralis", "Audio", "Auralis Buds 4 Wireless Earbuds (Lavender) | Original | Sealed Pack"),
        _make_listing("L-2", "Auralis", "Audio", "Auralis Buds 4 Wireless Earbuds Lavender - asli product, sealed | 100% Genuine ✅ Fast Delivery [Bill + Warranty] (Latest 2026 Model)"),
    ]
    res = ProductMatcher().match(rows)
    assert res.listing_to_group["L-1"] == res.listing_to_group["L-2"]


def test_specs_in_details_instead_of_title():
    rows = [
        _make_listing("L-1", "Nexa", "Mobiles", "Nexa Note 11 Pro 5G Smartphone", details="6GB/128GB; Black"),
        _make_listing("L-2", "Nexa", "Mobiles", "5G Smartphone Nexa Note 11 Pro - 6GB 128GB | Black", details=""),
    ]
    res = ProductMatcher().match(rows)
    assert res.listing_to_group["L-1"] == res.listing_to_group["L-2"]


def test_different_storage_capacities_remain_separate():
    rows = [
        _make_listing("L-1", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (Black, 8GB 128GB)"),
        _make_listing("L-2", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (Black, 8GB 256GB)"),
    ]
    res = ProductMatcher().match(rows)
    assert res.listing_to_group["L-1"] != res.listing_to_group["L-2"]


def test_different_ram_capacities_remain_separate():
    rows = [
        _make_listing("L-1", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (Silver, 6GB 128GB)"),
        _make_listing("L-2", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (Silver, 8GB 128GB)"),
    ]
    res = ProductMatcher().match(rows)
    assert res.listing_to_group["L-1"] != res.listing_to_group["L-2"]


def test_different_model_variants_remain_separate():
    rows = [
        _make_listing("L-1", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (Black, 6GB 128GB)"),
        _make_listing("L-2", "Nexa", "Mobiles", "Nexa P7 Pro 5G Smartphone (Black, 6GB 128GB)"),
        _make_listing("L-3", "Nexa", "Mobiles", "Nexa Note 11 5G Smartphone (Silver, 8GB 256GB)"),
        _make_listing("L-4", "Nexa", "Mobiles", "Nexa Note 11 Pro 5G Smartphone (Silver, 8GB 256GB)"),
        _make_listing("L-5", "Zentro", "Mobiles", "Zentro Z5 Smartphone (Graphite, 4GB 64GB)"),
        _make_listing("L-6", "Zentro", "Mobiles", "Zentro Z5s Smartphone (Graphite, 4GB 64GB)"),
    ]
    res = ProductMatcher().match(rows)
    assert res.listing_to_group["L-1"] != res.listing_to_group["L-2"]
    assert res.listing_to_group["L-3"] != res.listing_to_group["L-4"]
    assert res.listing_to_group["L-5"] != res.listing_to_group["L-6"]


def test_different_colors_separate_and_color_aliases_match():
    rows = [
        _make_listing("L-1", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (Black, 8GB 256GB)"),
        _make_listing("L-2", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (Midnight Black, 8GB 256GB)"),
        _make_listing("L-3", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (Silver, 8GB 256GB)"),
        _make_listing("L-4", "Zentro", "Mobiles", "Zentro Z6 Smartphone (Sky Blue, 6GB 128GB)"),
        _make_listing("L-5", "Zentro", "Mobiles", "Zentro Z6 Smartphone (Light Blue, 6GB 128GB)"),
        _make_listing("L-6", "Kairo", "Wearables", "Kairo Fit 2 Smartwatch (41mm, Pink Gold)"),
        _make_listing("L-7", "Kairo", "Wearables", "Kairo Fit 2 Smartwatch (41mm, Rose Gold)"),
    ]
    res = ProductMatcher().match(rows)
    assert res.listing_to_group["L-1"] == res.listing_to_group["L-2"]
    assert res.listing_to_group["L-1"] != res.listing_to_group["L-3"]
    assert res.listing_to_group["L-4"] == res.listing_to_group["L-5"]
    assert res.listing_to_group["L-6"] == res.listing_to_group["L-7"]


def test_different_shoe_sizes_and_watch_sizes_remain_separate():
    rows = [
        _make_listing("L-1", "Trekline", "Footwear", "Trekline Runner 4 Running Shoes for Men (Grey, UK 8)"),
        _make_listing("L-2", "Trekline", "Footwear", "Trekline Runner 4 Running Shoes for Men (Grey, UK 9)"),
        _make_listing("L-3", "Kairo", "Wearables", "Kairo Fit 2 Smartwatch (41mm, Black)"),
        _make_listing("L-4", "Kairo", "Wearables", "Kairo Fit 2 Smartwatch (45mm, Black)"),
    ]
    res = ProductMatcher().match(rows)
    assert res.listing_to_group["L-1"] != res.listing_to_group["L-2"]
    assert res.listing_to_group["L-3"] != res.listing_to_group["L-4"]


def test_different_pack_quantities_remain_separate():
    rows = [
        _make_listing("L-1", "Hydra", "Home", "Hydra Steel 750ml Insulated Water Bottle (Silver)"),
        _make_listing("L-2", "Hydra", "Home", "Pack of 2 - Hydra Steel 750ml Insulated Water Bottle (Silver)"),
        _make_listing("L-3", "Snuggle", "Home", "Snuggle Cotton Classic Bedsheet with 2 Pillow Covers (King, White)"),
        _make_listing("L-4", "Snuggle", "Home", "Snuggle Cotton Classic Bedsheet with 2 Pillow Covers (King, White) Combo Set of 2"),
    ]
    res = ProductMatcher().match(rows)
    assert res.listing_to_group["L-1"] != res.listing_to_group["L-2"]
    assert res.listing_to_group["L-3"] != res.listing_to_group["L-4"]


def test_different_battery_capacities_remain_separate():
    rows = [
        _make_listing("L-1", "Volta", "Electronics", "Volta PowerGo Slim Power Bank (10000 mAh, Black)"),
        _make_listing("L-2", "Volta", "Electronics", "Volta PowerGo Slim Power Bank (20000mAh, Black)"),
        _make_listing("L-3", "Volta", "Electronics", "Volta PowerGo Power Bank (20000mAh, Black)"),
    ]
    res = ProductMatcher().match(rows)
    assert len({res.listing_to_group["L-1"], res.listing_to_group["L-2"], res.listing_to_group["L-3"]}) == 3


def test_phone_versus_phone_accessory_never_grouped():
    rows = [
        _make_listing("L-1", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (Black, 6GB 128GB)"),
        _make_listing("L-2", "Shieldz", "Mobile Accessories", "Silicone Case Compatible with Nexa P7", details="Transparent shockproof cover."),
        _make_listing("L-3", "Shieldz", "Mobile Accessories", "Silicone Case Compatible with Nexa P7 Pro", details="Transparent shockproof cover."),
        _make_listing("L-4", "Shieldz", "Mobile Accessories", "Silicone Case Compatible with Nexa P7", details="Transparent shockproof cover."),
    ]
    res = ProductMatcher().match(rows)
    assert res.listing_to_group["L-1"] != res.listing_to_group["L-2"]
    assert res.listing_to_group["L-2"] != res.listing_to_group["L-3"]
    assert res.listing_to_group["L-2"] == res.listing_to_group["L-4"]


def test_missing_attributes_treated_as_unknown():
    # Missing all distinguishing specs should NOT auto-merge blindly; flagged as ambiguous
    rows = [
        _make_listing("L-1", "Nexa", "Mobiles", "Nexa P7 5G Smartphone"),
        _make_listing("L-2", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (8GB RAM, 256GB Storage, Black)"),
    ]
    p1 = preprocess_listing(rows[0])
    assert p1.attributes.ram_gb is None
    assert p1.attributes.storage_gb is None
    assert p1.attributes.color is None

    res = ProductMatcher().match(rows)
    assert res.listing_to_group["L-1"] != res.listing_to_group["L-2"]
    assert len(res.review_candidates) == 1
    assert "incomplete specs" in res.review_candidates[0].uncertainty_reason.lower()


def test_transitive_grouping_conflict_blocked():
    # L-1 is underspecified (missing RAM/storage/color) so it has no hard conflict
    # with either L-2 (8GB/256GB Black) or L-3 (6GB/128GB Silver).
    # Even with a lower match_threshold that allows L-1~L-2 to merge, group-level
    # validation MUST prevent L-1 from transitively merging L-2 and L-3.
    rows = [
        _make_listing("L-1", "Nexa", "Mobiles", "Nexa P7 5G Smartphone"),
        _make_listing("L-2", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (8GB 256GB, Black)"),
        _make_listing("L-3", "Nexa", "Mobiles", "Nexa P7 5G Smartphone (6GB 128GB, Silver)"),
    ]
    cfg = MatcherConfig(match_threshold=0.60, min_group_link_threshold=0.55)
    res = ProductMatcher(config=cfg).match(rows)
    assert res.listing_to_group["L-2"] != res.listing_to_group["L-3"]
    assert len(res.blocked_transitive_merges) >= 1


def test_deterministic_results_regardless_of_input_order():
    csv_path = PROJECT_ROOT / "listings.csv"
    df = pd.read_csv(csv_path, dtype={"id": str})
    rows_orig = df.to_dict(orient="records")
    rows_rev = list(reversed(rows_orig))

    res1 = ProductMatcher().match(rows_orig)
    res2 = ProductMatcher().match(rows_rev)

    assert res1.report["total_distinct_products"] == res2.report["total_distinct_products"]
    assert res1.report["duplicate_groups_count"] == res2.report["duplicate_groups_count"]

    # Equivalence partition over listing IDs must be identical
    groups1 = {frozenset(g.listing_ids) for g in res1.groups}
    groups2 = {frozenset(g.listing_ids) for g in res2.groups}
    assert groups1 == groups2


def test_all_listings_appear_exactly_once_in_groups_csv(tmp_path: Path):
    csv_path = PROJECT_ROOT / "listings.csv"
    result = run_pipeline(input_path=csv_path, output_dir=tmp_path)

    groups_df = pd.read_csv(tmp_path / "groups.csv", dtype=str)
    orig_df = pd.read_csv(csv_path, dtype=str)

    assert list(groups_df.columns) == ["id", "group_id"]
    assert len(groups_df) == 500
    assert groups_df["id"].isna().sum() == 0
    assert groups_df["group_id"].isna().sum() == 0
    assert set(groups_df["id"]) == set(orig_df["id"])
    assert groups_df["id"].nunique() == 500
    assert groups_df["group_id"].nunique() == result.report["total_distinct_products"]

    with (tmp_path / "report.json").open("r", encoding="utf-8") as f:
        report = json.load(f)
    assert report["total_listings_processed"] == 500
    assert (
        report["duplicate_groups_count"] + report["singleton_groups_count"]
        == report["total_distinct_products"]
    )
