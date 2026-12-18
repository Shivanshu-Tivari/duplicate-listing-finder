"""Hybrid entity-resolution matcher, constrained clustering, and confidence scorer.

Combines RapidFuzz token similarity, scikit-learn TF-IDF character n-gram
similarity, model agreement, and extracted specification agreement with strict
hard-conflict rejection and group-level compatibility validation.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocessing import PreprocessedListing, ProductAttributes, preprocess_listing

# Spec fields compared for conflict rejection and specification agreement
DISTINGUISHING_SPEC_FIELDS: tuple[str, ...] = (
    "ram_gb",
    "storage_gb",
    "color",
    "battery_mah",
    "wattage_w",
    "shoe_size_uk",
    "watch_size_mm",
    "volume_ml",
    "bed_size",
    "pack_qty",
)

# Model fields checked for hard conflict and model agreement
MODEL_FIELDS: tuple[str, ...] = (
    "product_type",
    "product_family",
    "model_number",
    "model_variant",
    "compatible_device",
)


@dataclass
class MatcherConfig:
    """Configurable thresholds and scoring weights for hybrid matching."""

    weight_token: float = 0.30
    weight_ngram: float = 0.20
    weight_model: float = 0.25
    weight_spec: float = 0.25
    match_threshold: float = 0.80
    review_threshold: float = 0.62
    min_group_link_threshold: float = 0.72
    high_confidence_threshold: float = 0.90
    medium_confidence_threshold: float = 0.80
    separate_renewed: bool = False
    flag_mixed_condition_for_review: bool = True


@dataclass
class PairEvaluation:
    """Detailed explainable evaluation of a candidate listing pair."""

    id_a: str
    id_b: str
    token_sim: float
    ngram_sim: float
    model_sim: float
    spec_sim: float
    composite_score: float
    matching_attributes: list[str]
    conflicting_attributes: list[str]
    uncertain_attributes: list[str]
    is_compatible: bool
    is_match: bool
    is_ambiguous: bool
    confidence_level: str
    reason: str
    uncertainty_reason: str = ""


@dataclass
class ProductGroup:
    """Cluster of listings representing a single distinct product."""

    group_id: str
    member_indices: list[int]
    listing_ids: list[str]
    normalized_identity: str
    confidence_score: float
    confidence_level: str
    matching_attributes: list[str]
    explanation: str
    has_mixed_condition: bool = False


@dataclass
class MatchingResult:
    """Complete result bundle produced by ProductMatcher."""

    listings: list[PreprocessedListing]
    groups: list[ProductGroup]
    listing_to_group: dict[str, str]
    group_by_id: dict[str, ProductGroup]
    review_candidates: list[PairEvaluation]
    blocked_transitive_merges: list[PairEvaluation]
    report: dict


def check_attribute_conflicts(
    a: ProductAttributes,
    b: ProductAttributes,
    separate_renewed: bool = False,
) -> list[str]:
    """Return human-readable list of hard identity attribute conflicts between two listings.

    Missing attributes (None) are treated as unknown, never automatically conflicting.
    """
    conflicts: list[str] = []

    if a.brand and b.brand and a.brand != b.brand:
        conflicts.append(f"brand: {a.brand} vs {b.brand}")

    if a.is_accessory != b.is_accessory:
        conflicts.append(
            f"product_class: {'accessory' if a.is_accessory else 'primary'} "
            f"vs {'accessory' if b.is_accessory else 'primary'}"
        )

    if (
        a.product_type is not None
        and b.product_type is not None
        and a.product_type != b.product_type
    ):
        conflicts.append(f"product_type: {a.product_type} vs {b.product_type}")

    if (
        a.compatible_device is not None
        and b.compatible_device is not None
        and a.compatible_device != b.compatible_device
    ):
        conflicts.append(
            f"compatible_device: {a.compatible_device} vs {b.compatible_device}"
        )

    if (
        a.product_family is not None
        and b.product_family is not None
        and a.product_family != b.product_family
    ):
        conflicts.append(f"product_family: {a.product_family} vs {b.product_family}")

    if (
        a.model_number is not None
        and b.model_number is not None
        and a.model_number != b.model_number
    ):
        conflicts.append(f"model_number: {a.model_number} vs {b.model_number}")

    if a.model_variant != b.model_variant:
        conflicts.append(f"model_variant: {a.model_variant} vs {b.model_variant}")

    for field_name in DISTINGUISHING_SPEC_FIELDS:
        val_a = getattr(a, field_name)
        val_b = getattr(b, field_name)
        if val_a is not None and val_b is not None and val_a != val_b:
            conflicts.append(f"{field_name}: {val_a} vs {val_b}")

    if separate_renewed and a.condition != b.condition:
        conflicts.append(f"condition: {a.condition} vs {b.condition}")

    return conflicts


def _compute_model_and_spec_agreement(
    a: ProductAttributes,
    b: ProductAttributes,
) -> tuple[float, float, list[str], list[str]]:
    """Compute model agreement, specification agreement, matched attrs, and uncertain attrs."""
    matched: list[str] = []
    uncertain: list[str] = []

    if a.brand and b.brand and a.brand == b.brand:
        matched.append(f"brand={a.brand}")

    # Model agreement
    model_scores: list[float] = []
    for f_name in MODEL_FIELDS:
        va = getattr(a, f_name)
        vb = getattr(b, f_name)
        if va is None and vb is None:
            continue
        if va is not None and vb is not None:
            if va == vb:
                model_scores.append(1.0)
                if not (f_name == "model_variant" and va == "base"):
                    matched.append(f"{f_name}={va}")
            else:
                model_scores.append(0.0)
        else:
            model_scores.append(0.25)
            uncertain.append(f"{f_name} missing on one listing")

    model_sim = sum(model_scores) / len(model_scores) if model_scores else 0.5

    # Specification agreement (treat missing as unknown with partial 0.25 credit)
    spec_scores: list[float] = []
    for f_name in DISTINGUISHING_SPEC_FIELDS:
        va = getattr(a, f_name)
        vb = getattr(b, f_name)
        if f_name == "pack_qty":
            # Only treat pack_qty as an active spec signal when >1 or other specs exist
            if va == 1 and vb == 1:
                continue
            if va == vb:
                spec_scores.append(1.0)
                matched.append(f"pack_qty={va}")
            else:
                spec_scores.append(0.0)
            continue

        if va is None and vb is None:
            continue
        if va is not None and vb is not None:
            if va == vb:
                spec_scores.append(1.0)
                matched.append(f"{f_name}={va}")
            else:
                spec_scores.append(0.0)
        else:
            spec_scores.append(0.25)
            uncertain.append(f"{f_name} missing on one listing")

    if not spec_scores:
        # No distinguishing spec beyond model (e.g., Lumio Vision 32 LED TV)
        spec_sim = 1.0 if model_sim >= 0.99 else 0.75
    else:
        spec_sim = sum(spec_scores) / len(spec_scores)

    if a.condition != b.condition:
        uncertain.append(f"condition differs ({a.condition} vs {b.condition})")

    return model_sim, spec_sim, matched, uncertain


def _confidence_label(
    score: float,
    uncertain_attrs: list[str],
    config: MatcherConfig,
) -> str:
    """Map heuristic composite score and uncertainty flags to High/Medium/Low."""
    if score >= config.high_confidence_threshold and not uncertain_attrs:
        return "High"
    if score >= config.medium_confidence_threshold:
        return "Medium"
    return "Low"


class ProductMatcher:
    """Hybrid product entity resolution and deterministic clustering engine."""

    def __init__(self, config: Optional[MatcherConfig] = None) -> None:
        self.config = config or MatcherConfig()

    def _build_ngram_matrix(self, listings: list[PreprocessedListing]) -> np.ndarray:
        """Compute TF-IDF character n-gram (3..5) cosine similarity matrix."""
        texts = [item.identity_text or item.raw_title.lower() for item in listings]
        if not texts:
            return np.zeros((0, 0), dtype=float)
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        tfidf = vectorizer.fit_transform(texts)
        return cosine_similarity(tfidf)

    def evaluate_pair(
        self,
        a: PreprocessedListing,
        b: PreprocessedListing,
        ngram_sim: float,
    ) -> PairEvaluation:
        """Score and explain similarity and compatibility between two listings."""
        conflicts = check_attribute_conflicts(
            a.attributes,
            b.attributes,
            separate_renewed=self.config.separate_renewed,
        )

        # RapidFuzz token-based similarity on normalized identity text
        sort_sim = fuzz.token_sort_ratio(a.identity_text, b.identity_text) / 100.0
        set_sim = fuzz.token_set_ratio(a.identity_text, b.identity_text) / 100.0
        token_sim = 0.65 * sort_sim + 0.35 * set_sim

        model_sim, spec_sim, matched, uncertain = _compute_model_and_spec_agreement(
            a.attributes, b.attributes
        )

        composite = (
            self.config.weight_token * token_sim
            + self.config.weight_ngram * ngram_sim
            + self.config.weight_model * model_sim
            + self.config.weight_spec * spec_sim
        )
        composite = float(round(max(0.0, min(1.0, composite)), 4))

        is_compatible = len(conflicts) == 0
        is_match = is_compatible and (composite >= self.config.match_threshold)

        uncertainty_reasons: list[str] = []
        if is_compatible and not is_match and composite >= self.config.review_threshold:
            if uncertain:
                uncertainty_reasons.append(
                    "Borderline score with incomplete specs: " + "; ".join(uncertain)
                )
            else:
                uncertainty_reasons.append(
                    f"Borderline similarity score ({composite:.3f}) below match threshold"
                )
        elif is_match:
            has_cond_diff = a.attributes.condition != b.attributes.condition
            has_missing = any("missing on one listing" in u for u in uncertain)
            if has_cond_diff and self.config.flag_mixed_condition_for_review:
                uncertainty_reasons.append(
                    f"Condition difference ({a.attributes.condition} vs {b.attributes.condition}); "
                    "grouped as same underlying product"
                )
            if has_missing:
                missing_msgs = [u for u in uncertain if "missing on one listing" in u]
                uncertainty_reasons.append(
                    "Matched despite missing attribute(s): " + "; ".join(missing_msgs)
                )

        is_ambiguous = len(uncertainty_reasons) > 0
        conf_level = (
            _confidence_label(composite, uncertain, self.config)
            if is_compatible
            else "Low"
        )

        if not is_compatible:
            reason = "Rejected due to attribute conflict(s): " + "; ".join(conflicts)
        elif is_match:
            reason = (
                f"Matched ({conf_level}, score={composite:.3f}) on "
                + (", ".join(matched) if matched else "text similarity")
            )
            if uncertain:
                reason += " | Notes: " + "; ".join(uncertain)
        else:
            reason = f"Below match threshold (score={composite:.3f})"

        return PairEvaluation(
            id_a=a.listing_id,
            id_b=b.listing_id,
            token_sim=round(token_sim, 4),
            ngram_sim=round(ngram_sim, 4),
            model_sim=round(model_sim, 4),
            spec_sim=round(spec_sim, 4),
            composite_score=composite,
            matching_attributes=matched,
            conflicting_attributes=conflicts,
            uncertain_attributes=uncertain,
            is_compatible=is_compatible,
            is_match=is_match,
            is_ambiguous=is_ambiguous,
            confidence_level=conf_level,
            reason=reason,
            uncertainty_reason="; ".join(uncertainty_reasons),
        )

    def _can_merge_groups(
        self,
        group_a_members: list[int],
        group_b_members: list[int],
        listings: list[PreprocessedListing],
        pair_cache: dict[tuple[int, int], PairEvaluation],
        ngram_matrix: np.ndarray,
    ) -> tuple[bool, Optional[PairEvaluation]]:
        """Validate group-level attribute compatibility and pairwise similarity before merging.

        Prevents naive transitive merges (e.g. A~B and A~C when B conflicts with C).
        """
        cross_scores: list[float] = []
        for u in group_a_members:
            for v in group_b_members:
                key = (min(u, v), max(u, v))
                ev = pair_cache.get(key)
                if ev is None:
                    ev = self.evaluate_pair(
                        listings[key[0]],
                        listings[key[1]],
                        float(ngram_matrix[key[0], key[1]]),
                    )
                    pair_cache[key] = ev
                if not ev.is_compatible:
                    return False, ev
                if ev.composite_score < self.config.min_group_link_threshold:
                    return False, ev
                cross_scores.append(ev.composite_score)

        avg_cross = sum(cross_scores) / len(cross_scores)
        if avg_cross < self.config.match_threshold:
            return False, None
        return True, None

    def match(self, raw_rows: list[dict]) -> MatchingResult:
        """Run full preprocessing, blocking, matching, grouping, and reporting."""
        start_time = time.perf_counter()

        listings = [preprocess_listing(row) for row in raw_rows]
        n = len(listings)
        ngram_matrix = self._build_ngram_matrix(listings)

        # Build blocks by (normalized_brand, normalized_category)
        # Keep category-aware blocking while allowing cross-check if category missing
        blocks: dict[tuple[str, str], list[int]] = {}
        for idx, item in enumerate(listings):
            key = (item.attributes.brand, item.attributes.category)
            blocks.setdefault(key, []).append(idx)

        pair_cache: dict[tuple[int, int], PairEvaluation] = {}
        candidate_edges: list[tuple[float, str, str, int, int]] = []
        review_candidates: list[PairEvaluation] = []

        for _, member_idxs in sorted(blocks.items()):
            for i, j in itertools.combinations(member_idxs, 2):
                key = (min(i, j), max(i, j))
                ev = self.evaluate_pair(
                    listings[key[0]],
                    listings[key[1]],
                    float(ngram_matrix[key[0], key[1]]),
                )
                pair_cache[key] = ev
                if ev.is_match:
                    candidate_edges.append(
                        (-ev.composite_score, listings[key[0]].listing_id, listings[key[1]].listing_id, key[0], key[1])
                    )
                if ev.is_ambiguous:
                    review_candidates.append(ev)

        # Deterministic edge ordering: highest similarity first, tie-broken by listing IDs
        candidate_edges.sort()

        # Disjoint-group tracking with group-level validation (no naive transitive merges)
        group_of: list[int] = list(range(n))
        groups_map: dict[int, list[int]] = {i: [i] for i in range(n)}
        blocked_transitive: list[PairEvaluation] = []

        for _, _, _, u, v in candidate_edges:
            gu = group_of[u]
            gv = group_of[v]
            if gu == gv:
                continue

            can_merge, blocker = self._can_merge_groups(
                groups_map[gu],
                groups_map[gv],
                listings,
                pair_cache,
                ngram_matrix,
            )
            if not can_merge:
                if blocker is not None:
                    blocker_copy = PairEvaluation(
                        id_a=listings[u].listing_id,
                        id_b=listings[v].listing_id,
                        token_sim=pair_cache[(u, v)].token_sim,
                        ngram_sim=pair_cache[(u, v)].ngram_sim,
                        model_sim=pair_cache[(u, v)].model_sim,
                        spec_sim=pair_cache[(u, v)].spec_sim,
                        composite_score=pair_cache[(u, v)].composite_score,
                        matching_attributes=pair_cache[(u, v)].matching_attributes,
                        conflicting_attributes=blocker.conflicting_attributes,
                        uncertain_attributes=pair_cache[(u, v)].uncertain_attributes,
                        is_compatible=False,
                        is_match=False,
                        is_ambiguous=True,
                        confidence_level="Low",
                        reason=pair_cache[(u, v)].reason,
                        uncertainty_reason=(
                            f"Transitive group merge blocked between {blocker.id_a} and {blocker.id_b}: "
                            + (
                                "; ".join(blocker.conflicting_attributes)
                                if blocker.conflicting_attributes
                                else f"cross-pair score {blocker.composite_score:.3f} below threshold"
                            )
                        ),
                    )
                    blocked_transitive.append(blocker_copy)
                    review_candidates.append(blocker_copy)
                continue

            # Merge smaller group ID into smaller representative for determinism
            target, source = (gu, gv) if min(groups_map[gu]) < min(groups_map[gv]) else (gv, gu)
            for member in groups_map[source]:
                group_of[member] = target
                groups_map[target].append(member)
            del groups_map[source]

        # Build deterministic final ProductGroup objects ordered by first appearance
        ordered_clusters = sorted(groups_map.values(), key=lambda members: min(members))
        product_groups: list[ProductGroup] = []
        listing_to_group: dict[str, str] = {}
        group_by_id: dict[str, ProductGroup] = {}

        for seq_idx, members in enumerate(ordered_clusters, start=1):
            members_sorted = sorted(members)
            group_id = f"G-{seq_idx:03d}"
            member_ids = [listings[m].listing_id for m in members_sorted]
            for lid in member_ids:
                listing_to_group[lid] = group_id

            # Compute group-level heuristic confidence & explanation
            if len(members_sorted) == 1:
                rec = listings[members_sorted[0]]
                g_conf = 1.0
                g_level = "High"
                g_matched = [f"brand={rec.attributes.brand}"]
                g_expl = "Singleton product; no duplicate listings matched."
                norm_ident = rec.attributes.identity_summary()
                mixed_cond = False
            else:
                pair_evals = [
                    pair_cache[(min(a_idx, b_idx), max(a_idx, b_idx))]
                    for a_idx, b_idx in itertools.combinations(members_sorted, 2)
                ]
                avg_score = sum(p.composite_score for p in pair_evals) / len(pair_evals)
                min_score = min(p.composite_score for p in pair_evals)
                conditions = {listings[m].attributes.condition for m in members_sorted}
                mixed_cond = len(conditions) > 1
                any_uncertain = any(p.uncertain_attributes for p in pair_evals)

                g_conf = round(float(avg_score), 4)
                if g_conf >= self.config.high_confidence_threshold and not any_uncertain:
                    g_level = "High"
                elif g_conf >= self.config.medium_confidence_threshold:
                    g_level = "Medium"
                else:
                    g_level = "Low"

                # Common matched attributes across pairs
                common_attrs = set(pair_evals[0].matching_attributes)
                for p in pair_evals[1:]:
                    common_attrs &= set(p.matching_attributes)
                g_matched = sorted(common_attrs)

                # Choose richest identity summary (most non-missing fields)
                norm_ident = max(
                    (listings[m].attributes.identity_summary() for m in members_sorted),
                    key=len,
                )
                g_expl = (
                    f"Grouped {len(members_sorted)} listings (avg_sim={avg_score:.3f}, "
                    f"min_sim={min_score:.3f}) matching on: "
                    + (", ".join(g_matched) if g_matched else norm_ident)
                )
                if mixed_cond:
                    g_expl += " [Note: includes mixed new/renewed condition listings]"

            pg = ProductGroup(
                group_id=group_id,
                member_indices=members_sorted,
                listing_ids=member_ids,
                normalized_identity=norm_ident,
                confidence_score=g_conf,
                confidence_level=g_level,
                matching_attributes=g_matched,
                explanation=g_expl,
                has_mixed_condition=mixed_cond,
            )
            product_groups.append(pg)
            group_by_id[group_id] = pg

        elapsed_sec = round(time.perf_counter() - start_time, 4)

        # Deduplicate & sort review candidates deterministically
        seen_pairs: set[tuple[str, str]] = set()
        unique_reviews: list[PairEvaluation] = []
        for rv in sorted(
            review_candidates, key=lambda x: (-x.composite_score, x.id_a, x.id_b)
        ):
            k = (min(rv.id_a, rv.id_b), max(rv.id_a, rv.id_b))
            if k not in seen_pairs:
                seen_pairs.add(k)
                unique_reviews.append(rv)

        duplicate_groups = [g for g in product_groups if len(g.listing_ids) > 1]
        singleton_groups = [g for g in product_groups if len(g.listing_ids) == 1]
        listings_in_dup_groups = sum(len(g.listing_ids) for g in duplicate_groups)
        redundant_listings = listings_in_dup_groups - len(duplicate_groups)

        avg_conf_matched = (
            round(
                sum(g.confidence_score for g in duplicate_groups) / len(duplicate_groups),
                4,
            )
            if duplicate_groups
            else 0.0
        )

        high_matched = sum(1 for g in duplicate_groups if g.confidence_level == "High")
        med_matched = sum(1 for g in duplicate_groups if g.confidence_level == "Medium")
        low_matched = sum(1 for g in duplicate_groups if g.confidence_level == "Low")

        report = {
            "total_listings_processed": len(listings),
            "total_distinct_products": len(product_groups),
            "duplicate_groups_count": len(duplicate_groups),
            "singleton_groups_count": len(singleton_groups),
            "listings_in_duplicate_groups": listings_in_dup_groups,
            "redundant_listings": redundant_listings,
            "average_confidence_matched_groups": avg_conf_matched,
            "confidence_counts_matched_groups": {
                "High": high_matched,
                "Medium": med_matched,
                "Low": low_matched,
            },
            "ambiguous_matches_count": len(unique_reviews),
            "blocked_transitive_merges_count": len(blocked_transitive),
            "processing_time_seconds": elapsed_sec,
            "confidence_note": (
                "Confidence scores are heuristic explainable similarity scores in [0, 1], "
                "not statistically calibrated probabilities."
            ),
        }

        return MatchingResult(
            listings=listings,
            groups=product_groups,
            listing_to_group=listing_to_group,
            group_by_id=group_by_id,
            review_candidates=unique_reviews,
            blocked_transitive_merges=blocked_transitive,
            report=report,
        )
