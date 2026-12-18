# Duplicate Listing Finder

An explainable, deterministic hybrid entity-resolution service that groups duplicate marketplace product listings from different sellers while strictly preventing false merges across similar-looking variants.

## Overview

Online marketplaces often show multiple listings for the exact same product because sellers format titles differently, reorder words, split specifications between `title` and `details`, include promotional text, and introduce spelling errors. At the same time, closely related products (e.g., `Nexa P7` vs. `Nexa P7 Pro`, `128GB` vs. `256GB`, `UK 8` vs. `UK 9`, single unit vs. `Pack of 2`, or a phone vs. its silicone case) have nearly identical titles and must never be merged.

This project implements a lightweight, fully explainable Python matching pipeline tailored for the 500-listing marketplace dataset (`listings.csv`), producing `groups.csv`, `report.json`, `group_details.csv`, and `review_candidates.csv`.

## Problem Statement

Given 500 marketplace product listings with columns (`id`, `seller`, `brand`, `category`, `title`, `details`, `price`), group listings that represent the exact same underlying product while avoiding incorrect grouping of distinct configurations or variants. False positives (false merges) and false negatives (missed duplicates) are treated as equally important.

## Dataset Description

The provided `listings.csv` contains **500 listings** across **13 brands** and **9 categories** (377 rows have empty `details`):

- **Categories:** `Mobiles` (163), `Electronics` (76), `Footwear` (67), `Home` (46), `Wearables` (42), `Kitchen` (40), `Audio` (39), `Bags` (20), `Mobile Accessories` (7)
- **Brands:** `Nexa` (114), `Trekline` (87), `Zentro` (49), `Kairo` (42), `Volta` (42), `Auralis` (39), `Pristine` (31), `Snuggle` (27), `Lumio` (19), `Hydra` (19), `Clickr` (15), `Zest` (9), `Shieldz` (7)

## Key Features

- **Text & Unit Normalization:** Unicode NFKC normalization, promo/emoji stripping, spelling recovery (`Smartphoen`, `Botle`, `Earbudss`, `Nexaa`, `Treklinea`, etc.), and unit canonicalization (`128 GB` -> `128gb`, `12 Watt` -> `12w`, `10000 mAh` -> `10000mah`, `1L` -> `1000ml`).
- **Category-Specific Attribute Extraction:** Extracts brand, product type, family, model number, variant suffixes (`Pro`, `Max`, `Lite`, `Slim`, `s`), RAM, storage, normalized color, battery capacity, wattage, shoe size (UK), watch size (mm), volume (ml), bedsheet size, pack quantity, condition, and accessory compatibility.
- **Hybrid Similarity Scoring:** Combines RapidFuzz token similarity, Scikit-learn TF-IDF character n-gram (3–5) cosine similarity, model agreement, and specification agreement with configurable weights and thresholds.
- **Strict Conflict Prevention:** Rejects pairs with conflicting identity attributes regardless of surface text similarity, and treats missing attributes as *unknown* (never automatically equal or conflicting).
- **Conflict-Free Deterministic Clustering:** Avoids naive connected components; validates group-level attribute compatibility and cross-group pairwise similarity before every merge, and assigns stable `G-001`..`G-NNN` IDs.
- **Explainability & Audit Trail:** Generates human-readable match explanations, heuristic confidence levels (`High`, `Medium`, `Low`), and a `review_candidates.csv` queue for ambiguous/mixed-condition pairs.

## Technology Stack

- **Python 3.11**
- **Pandas** — CSV I/O and tabular report generation
- **RapidFuzz** — Token-based fuzzy similarity (`token_sort_ratio`, `token_set_ratio`) and fuzzy brand recovery
- **Scikit-learn** — TF-IDF character n-gram (`char_wb`, `(3, 5)`) cosine similarity
- **Regular Expressions (`re`) & `unicodedata`** — Deterministic preprocessing and attribute extraction
- **Pytest** — Automated unit and integration verification

## Architecture and Matching Workflow

```text
listings.csv
   │
   ▼
[1. Preprocessing & Extraction]  (preprocessing.py)
   │  Unicode/case norm, promo removal, typo fix, unit norm, attribute parsing
   ▼
[2. Brand & Category Blocking]   (matcher.py)
   │  Partition into (canonical_brand, canonical_category) blocks
   ▼
[3. Pairwise Conflict Check & Hybrid Scoring]
   │  Reject hard conflicts -> Score: token + char n-gram + model + spec
   ▼
[4. Constrained Deterministic Clustering]
   │  Sort edges (-score, id_a, id_b) -> validate group compatibility -> assign G-001..G-NNN
   ▼
[5. Outputs & Summary]           (main.py)
   └─> groups.csv, report.json, group_details.csv, review_candidates.csv
```

## Preprocessing Approach

Implemented in [preprocessing.py](preprocessing.py):
1. Combine `title` and `details` (treating missing `details` as empty).
2. Normalize Unicode (`NFKC`), lowercase, strip non-ASCII decorative characters (e.g., `✅`), and protect decimal quantities (`1.2L`, `1.8L`) during punctuation cleanup.
3. Standardize units (`6GB + 128GB` -> `6gb 128gb`, `12 Watt` -> `12w`, `10000 mAh` -> `10000mah`, `750 ml` -> `750ml`).
4. Fix known typos (`smartphoen` -> `smartphone`, `botle` -> `bottle`, `earbudss` -> `earbuds`, `shoe` -> `shoes`) and recover brand typos (`nexaa`, `treklinea`, `kairoa`, `zentroa`, etc.) using dictionary + RapidFuzz ratio matching.
5. Remove promotional phrases (`Original`, `Sealed Pack`, `100% Genuine`, `asli product`, `Best Price`, `Fast Delivery`, `Bill + Warranty`, `with 1 Year Warranty`, `Latest 2026 Model`).
6. Extract condition (`Certified Renewed`, `Renewed`, `Refurbished`) into metadata and strip it from product identity text.
7. Inject canonical `brand` into `identity_text` when sellers omit the brand from the title (e.g., `"P7 Pro 5G Smartphoen"` under brand `Nexa`).

## Attribute Extraction

Extracted into the `ProductAttributes` dataclass:
- **Core identity:** `brand`, `category`, `product_type`, `product_family`, `model_number`, `model_variant` (`base`, `pro`, `max`, `lite`, `slim`, `s`)
- **Specifications:** `ram_gb`, `storage_gb`, `battery_mah`, `wattage_w`, `volume_ml`, `watch_size_mm`, `shoe_size_uk`, `bed_size`, `pack_qty` (defaults to `1`; ignores component counts like `"2 Pillow Covers"` or `"3 Jars"`)
- **Accessories:** `is_accessory` and `compatible_device` (e.g., `"nexa p7"` vs `"nexa p7 pro"`)
- **Color normalization (data-justified):**
  - `Midnight Black`, `Matte Black` -> `black`
  - `Ocean Blue` -> `blue`
  - `Sky Blue`, `Light Blue` -> `light blue`
  - `Mint Green` -> `green`
  - `Pink Gold`, `Rose Gold` -> `rose gold` (distinct from `pink` on fitness bands)
- **Missing attributes:** Stored as `None` (unknown) and never treated as automatically equal or conflicting.

## Similarity Scoring

For conflict-free candidate pairs within each `(brand, category)` block, [matcher.py](matcher.py) computes a configurable weighted composite score in `[0, 1]`:

$$\text{score} = 0.30 \cdot S_{\text{token}} + 0.20 \cdot S_{\text{ngram}} + 0.25 \cdot S_{\text{model}} + 0.25 \cdot S_{\text{spec}}$$

- **$S_{\text{token}}$ (`0.30`):** Blend of RapidFuzz `token_sort_ratio` (`0.65`) and `token_set_ratio` (`0.35`) on cleaned `identity_text`.
- **$S_{\text{ngram}}$ (`0.20`):** Cosine similarity over `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))`.
- **$S_{\text{model}}$ (`0.25`):** Agreement on `product_type`, `product_family`, `model_number`, `model_variant`, and `compatible_device`.
- **$S_{\text{spec}}$ (`0.25`):** Agreement over union of non-missing distinguishing specs (`1.0` for match, `0.25` partial unknown credit when missing on one side).

Default thresholds: `match_threshold = 0.80`, `review_threshold = 0.62`, `min_group_link_threshold = 0.72`.

## Grouping Strategy

1. Candidate pairs passing all hard conflict checks with `composite_score >= 0.80` are sorted deterministically by `(-composite_score, id_a, id_b)`.
2. Before merging two groups $G_a$ and $G_b$, `_can_merge_groups` checks **every cross-group pair** $(u, v) \in G_a \times G_b$ for:
   - Zero hard attribute conflicts (preventing an underspecified listing $A$ from transitively bridging conflicting listings $B$ and $C$),
   - Minimum pairwise link score $\ge 0.72$, and
   - Average cross-group similarity $\ge 0.80$.
3. Final clusters are sorted by earliest listing index and assigned stable IDs `G-001` through `G-NNN`. Every input listing belongs to exactly one group.

## Confidence Calculation

Pair and group confidence scores are **heuristic explainable similarity/evidence scores in `[0, 1]`**, **not** statistically calibrated probabilities (no labeled ground truth is provided with the dataset).
- **High (`score >= 0.90` and no uncertainty flags):** Full attribute agreement and strong lexical/character similarity.
- **Medium (`0.80 <= score < 0.90`, or `score >= 0.80` with uncertainty flags):** Strong match that involves condition differences (`new_or_unspecified` vs `renewed`) or minor unknown attributes.
- **Low (`score < 0.80`):** Weak or borderline candidates routed to `review_candidates.csv` rather than auto-merged.

## Installation

```bash
pip install -r requirements.txt
```

## Execution Commands

Run with default `listings.csv`:
```bash
python main.py
```

Run with a custom input CSV file:
```bash
python main.py --input listings.csv
```

Optional flags:
```bash
python main.py --input listings.csv --match-threshold 0.80 --review-threshold 0.62 --separate-renewed
```

## Testing Commands

```bash
python -m pytest -v
```

## Output Files

- `groups.csv` — Mandatory two-column output (`id,group_id`) with exactly 500 rows, one per listing ID.
- `report.json` — Computed execution metrics (counts, confidence breakdown, ambiguous count, runtime).
- `group_details.csv` — Full listing columns alongside `condition`, `group_id`, `group_size`, `normalized_product_identity`, `confidence_score`, `confidence_level`, and `matching_explanation`.
- `review_candidates.csv` — Ambiguous/mixed-condition/borderline candidate pairs with similarity breakdown and `uncertainty_reason`.

## Actual Results (500 Listings)

Computed directly from `listings.csv` (`report.json`):

| Metric | Value |
| --- | ---: |
| Total listings processed | 500 |
| Total distinct products (`groups.csv` unique `group_id`s) | 160 |
| Duplicate groups (`size > 1`) | 126 |
| Singleton groups (`size == 1`) | 34 |
| Listings in duplicate groups | 466 |
| Redundant listings (extra copies beyond 1 per group) | 340 |
| Average confidence for matched groups (heuristic) | 0.9845 |
| Matched group confidence levels | High: 118, Medium: 8, Low: 0 |
| Ambiguous review candidates | 54 |
| Blocked transitive merges | 0 |
| Processing time | 1.9972s |

## Example Matching and Non-Matching Products

### Matched Duplicate Examples
- **Word order, promo removal, condition & color alias (`G-003`, 7 listings):**
  - `L-003`: `5G Smartphone Nexa P8 - 8GB 256GB | Midnight Black | Original | Sealed Pack`
  - `L-004`: `Nexa P8 5G Smartphone (Black, 8gb + 256gb) Certified Renewed`
  - `L-163`: `P8 Midnight Black 8GB RAM, 256GB Storage 5G Smartphone - Best Price`
- **Specs in `details` + spelling mistake + promo removal (`G-007`, 6 listings):**
  - `L-008`: `5G Smartphoen Nexa Note 11 - 8GB/256GB | Silver | Original | Sealed Pack`
  - `L-353`: `Nexa Note 11 5G Smartphone [Bill + Warranty]` (`details`: `Silver; 8GB RAM, 256GB Storage`)
- **Wattage normalization + brand typo (`G-002`, 6 listings):**
  - `L-002`: `SmartBulb WiFi LED Bulb (12 Watt) | 100% Genuine`
  - `L-175`: `WiFi LED Bulb SmartBulb - 12W with 1 Year Warranty`

### Rejected Non-Matching Examples
- **Model variant conflict:** `Nexa P7` (`L-249`) vs. `Nexa P7 Pro` (`L-200`), `Nexa Note 11` vs. `Nexa Note 11 Pro`, `Zentro Z5` vs. `Zentro Z5s`.
- **Memory / Storage conflict:** `6GB / 128GB` (`L-249`) vs. `8GB / 256GB` (`L-037`).
- **Battery capacity & variant conflict:** `Volta PowerGo Slim 10000mAh` (`L-039`) vs. `20000mAh` (`L-012`) vs. `Volta PowerGo 20000mAh` (`L-043`).
- **Size conflicts:** `Trekline Runner 4 UK 8` (`L-018`) vs. `UK 9` (`L-208`); `Kairo Fit 2 41mm` (`L-429`) vs. `45mm` (`L-102`).
- **Pack quantity conflict:** Single `Hydra Steel 750ml Silver` (`L-029`) vs. `Pack of 2` (`L-033`); Single `Snuggle Cotton Classic King White` (`L-281`) vs. `Combo Set of 2` (`L-198`).
- **Phone vs. accessory:** `Nexa P7` (`L-249`) vs. `Shieldz Silicone Case Compatible with Nexa P7` (`L-016`), and `Case for Nexa P7` (`L-016`) vs. `Case for Nexa P7 Pro` (`L-064`).

## Assumptions and Limitations

- **Renewed / Refurbished Listings:** Underlying product identity is treated as distinct from listing condition (`Certified Renewed`, `Renewed`, `Refurbished`), so renewed units are grouped with new listings of the exact same SKU/specs/color to support catalog consolidation and price comparison (consistent with stripping marketing/condition noise). Because marketplace policies may prefer separate catalog pages for refurbished items, all 54 mixed-condition matched pairs are flagged as `Medium` confidence and emitted to `review_candidates.csv` (and `--separate-renewed` is available to keep them separate).
- **Color Aliases:** Color pairs such as `Midnight Black`/`Black` (Nexa), `Matte Black`/`Black` (Hydra), `Ocean Blue`/`Blue` (Nexa), `Sky Blue`/`Light Blue` (Zentro), `Mint Green`/`Green` (Zentro), and `Pink Gold`/`Rose Gold` (Kairo) are normalized only where justified by the catalog's exclusive color palettes.
- **No Labeled Ground Truth:** Confidence scores are explainable heuristic metrics, not calibrated probabilities; precision/recall cannot be reported without labeled pairs.
- **Scale Scope:** The current in-memory implementation is specifically designed for the 500-listing assessment dataset (pairwise evaluation within `(brand, category)` blocks).

---

## Design Note: Scaling to 20 Million Listings

> *Note: The current implementation is intentionally lightweight and designed for 500 records in-memory; the architecture below describes how to scale this system to 20 million listings with 100,000 new listings arriving daily.*

- **Distributed Ingestion & Normalization Pipelines:** Ingest raw seller feeds through a streaming/batch pipeline (e.g., Kafka + Spark/Flink workers) that runs stateless Unicode normalization, promo removal, spelling correction, unit standardization, and category-specific attribute extraction once per listing, storing normalized records and structured attribute JSON in partitioned column/document storage.
- **Multi-Stage Blocking & ANN Retrieval (Avoiding $O(N^2)$ Comparisons):** Partition candidates by `(canonical_brand, canonical_category, product_type)` and route large blocks through an inverted token index (OpenSearch/Elasticsearch on model/spec tokens) plus dense/sparse Approximate Nearest Neighbor (ANN) retrieval (FAISS/HNSW over character n-gram or quantized embeddings) to retrieve only the top-$K$ (e.g., $K = 20\text{–}50$) candidates per listing instead of all-pairs comparisons.
- **Hybrid Scoring with Strict Attribute Conflict Gates:** Apply fast vectorized hard-conflict filters (model number, variant suffix, RAM/storage, size, pack quantity, accessory class) on retrieved candidates before computing the weighted hybrid similarity score (`token + char n-gram + model + spec`), preventing high lexical overlap from ever merging distinct configurations.
- **Incremental Daily Processing (100,000 New Listings/Day):** Maintain a canonical **Product Group Catalog** containing each group's centroid text representation and merged attribute profile (`group_id`, consensus specs, member count); match each daily batch of 100,000 incoming listings *only against existing group centroids and within the daily batch*, avoiding full re-clustering of all 20 million historical listings.
- **Parallel Workers, Scalable Storage & Safe Concurrent Updates:** Shard matching workers by `(brand, category)` key so all listings for a brand/category route deterministically to the same partition, backed by distributed transactional storage (e.g., PostgreSQL/CockroachDB or DynamoDB with optimistic locking/versioning) that preserves immutable `G-...` group IDs, supports atomic split/merge operations, and prevents race conditions during concurrent updates.
- **Continuous Quality Monitoring & Human-in-the-Loop Feedback:** Track operational and quality metrics continuously—precision/recall on stratified human-audited samples, false-merge alerts (e.g., high intra-group price variance or seller dispute flags), missed-duplicate rates from search logs, score/confidence distribution drift, and automated routing of borderline (`review_candidates`) and mixed-condition pairs to human reviewers whose labels feed back into threshold tuning and typo/alias dictionaries.
