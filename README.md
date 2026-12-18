# Duplicate Listing Finder

A Python-based intelligent product matching system that identifies duplicate marketplace listings and groups them together while keeping different product variants separate.

## Overview

Online marketplaces often have multiple sellers listing the same product using different titles, descriptions, spelling, and promotional words. This makes it difficult for customers to find products and compare prices.

The Duplicate Listing Finder solves this problem by analyzing product information, identifying similarities, and grouping listings that represent the same product.

Unlike basic text matching, this solution also checks important product specifications to reduce incorrect matches.

## Project Results

The system was successfully executed on the provided dataset of 500 product listings.

| Metric | Result |
|---|---:|
| Total listings processed | 500 |
| Distinct products identified | 160 |
| Groups containing duplicates | 126 |
| Unique product groups | 34 |
| Listings belonging to duplicate groups | 466 |
| Redundant listings identified | 340 |
| Average matching confidence | 98.45% |
| High-confidence groups | 118 |
| Medium-confidence groups | 8 |
| Candidates flagged for review | 54 |
| Automated tests passed | 16/16 |
| Observed execution time | 0.74 seconds |

> The confidence score represents the strength of matching evidence, not verified model accuracy. Execution time may vary depending on the system.

## Key Features

- Identifies duplicate products across different sellers.
- Handles spelling mistakes and different word ordering.
- Removes unnecessary promotional words.
- Extracts important product specifications from titles and descriptions.
- Prevents products with conflicting specifications from being grouped together.
- Generates confidence scores and understandable matching explanations.
- Flags uncertain matches for manual review.
- Produces structured CSV and JSON reports.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core application development |
| Pandas | Dataset processing and report generation |
| RapidFuzz | Fuzzy text matching |
| Scikit-learn | TF-IDF and cosine similarity |
| Regular Expressions | Text cleaning and attribute extraction |
| Pytest | Automated testing |
| Git & GitHub | Version control |

## Dataset

The provided dataset contains 500 marketplace listings across 13 brands and 9 product categories.

Each listing contains the following information:

| Column | Description |
|---|---|
| id | Unique listing identifier |
| seller | Seller information |
| brand | Product brand |
| category | Product category |
| title | Product title |
| details | Additional product specifications |
| price | Listing price |

The dataset includes mobiles, electronics, footwear, wearables, kitchen products, home products, audio devices, bags, and mobile accessories.

## How It Works

The system follows a five-step matching process.

```text
          Input Dataset
                |
                v
     Text Cleaning & Normalization
                |
                v
      Product Attribute Extraction
                |
                v
       Hybrid Similarity Matching
                |
                v
       Conflict-Aware Grouping
                |
                v
      Results & Confidence Reports
```

### Step 1: Data Cleaning

Product titles and descriptions are cleaned to make comparisons more consistent.

The system:

- Converts text into lowercase.
- Removes unnecessary punctuation and promotional phrases.
- Corrects known spelling mistakes.
- Standardizes measurement units.
- Combines titles and additional product details.

For example:

```text
Before:
Nexa P8 5G Smartphoen - 8 GB / 256 GB
Midnight Black | Original | Best Price

After:
nexa p8 5g smartphone 8gb 256gb black
```

This helps the system focus on actual product information instead of seller-specific formatting.

### Step 2: Product Attribute Extraction

Regular expressions and category-specific rules are used to extract important product attributes, including:

- Brand and model number
- Product type and model variant
- RAM and storage capacity
- Color
- Battery capacity and wattage
- Product size and volume
- Pack quantity
- Accessory compatibility

Missing information is treated as unknown rather than automatically considered a match or conflict.

### Step 3: Candidate Selection

Instead of comparing every listing with every other listing, the system initially organizes products according to their normalized brand and category.

For example, a Nexa smartphone is primarily compared with other Nexa smartphones rather than shoes, kitchen appliances, or unrelated electronics.

This reduces unnecessary comparisons and improves processing efficiency.

### Step 4: Hybrid Similarity Matching

The system combines four different matching techniques.

| Matching technique | Weight | Purpose |
|---|---:|---|
| Fuzzy text similarity | 30% | Handles spelling mistakes and word ordering |
| TF-IDF cosine similarity | 20% | Measures character-level text similarity |
| Model agreement | 25% | Checks product models and variants |
| Specification agreement | 25% | Compares important product attributes |

The final similarity score is calculated as:

```text
Final Score =
    0.30 × Text Similarity
  + 0.20 × Character Similarity
  + 0.25 × Model Agreement
  + 0.25 × Specification Agreement
```

The default matching threshold is 0.80.

However, a high similarity score alone is not sufficient. If important specifications conflict, the system rejects the match.

### Step 5: Product Grouping

Matching listings are assigned a common group ID.

Before merging two groups, the system checks whether their members have compatible specifications and sufficient similarity.

This prevents incorrect indirect grouping.

For example:

```text
Product A: Nexa P7 128GB
Product B: Nexa P7
Product C: Nexa P7 256GB
```

Although Product B may appear similar to both products, the system prevents Product A and Product C from being placed in the same group because their storage capacities conflict.

Every listing receives exactly one group ID, including products that have no duplicates.

## Example: Duplicate Products

The following listings represent the same underlying product configuration.

| Listing title | Group ID |
|---|---|
| Nexa P8 5G Smartphone, 8GB 256GB, Black | G-003 |
| 5G Smartphone Nexa P8, Midnight Black, 8GB 256GB | G-003 |
| P8 Midnight Black, 8GB RAM, 256GB Storage | G-003 |

Despite differences in wording and formatting, their important product attributes match.

## Example: Different Products

The following products must remain separate.

| Product A | Product B | Reason |
|---|---|---|
| Nexa P7 | Nexa P7 Pro | Different model variants |
| 128GB Smartphone | 256GB Smartphone | Different storage |
| 6GB RAM | 8GB RAM | Different memory |
| 10000mAh Power Bank | 20000mAh Power Bank | Different battery capacity |
| UK Size 8 Shoes | UK Size 9 Shoes | Different sizes |
| Single Water Bottle | Pack of 2 Bottles | Different quantities |
| Nexa P7 Smartphone | Nexa P7 Silicone Case | Different product types |

These checks help reduce false matches even when product titles are highly similar.

## Confidence Scoring

The system provides confidence scores to explain the strength of each match.

| Confidence | Meaning |
|---|---|
| High | Score of at least 0.90 with strong matching evidence and no uncertainty flags |
| Medium | Score of at least 0.80 with some uncertainty, or a score below 0.90 |
| Low | Score below 0.80; considered for review rather than automatic grouping |

Uncertain candidates are recorded separately for manual review.

The confidence score is a heuristic similarity measure, not a statistically calibrated probability.

## Project Structure

```text
duplicate-listing-finder/
|
|-- main.py
|-- app.py
|-- preprocessing.py
|-- matcher.py
|-- listings.csv
|-- requirements.txt
|-- README.md
|-- .gitignore
|
|-- tests/
|   |-- test_matcher.py
|
|-- groups.csv
|-- report.json
|-- group_details.csv
|-- review_candidates.csv
```

### Main Components

| File | Responsibility |
|---|---|
| main.py | Runs the application and generates reports |
| app.py | Lightweight Streamlit dashboard for interactive inspection and CSV export |
| preprocessing.py | Cleans text and extracts product attributes |
| matcher.py | Calculates similarity and groups duplicate products |
| test_matcher.py | Tests matching logic and output correctness |
| listings.csv | Original input dataset |

## Installation and Setup

### Prerequisites

- Python 3.11 or a compatible Python version
- pip
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Shivanshu-Tivari/duplicate-listing-finder.git
cd duplicate-listing-finder
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Run the application

```bash
python main.py
```

To use a custom dataset:

```bash
python main.py --input listings.csv
```

To keep renewed products separate from new products:

```bash
python main.py --separate-renewed
```

### 4. Run the local Streamlit demo

```bash
streamlit run app.py
```

If `streamlit` is not directly on `PATH`, use:

```bash
python -m streamlit run app.py
```

The dashboard supports both the included `listings.csv` dataset and custom CSV uploads, runs duplicate detection on demand, provides searchable tables for groups, listings, confidence scores, and review candidates, and allows downloading `groups.csv`, `group_details.csv`, `review_candidates.csv`, and `report.json`.

## Sample Execution Output

```text
DUPLICATE LISTING FINDER - EXECUTION SUMMARY

Total listings processed        : 500
Total distinct products         : 160
Duplicate groups                : 126
Singleton groups                : 34
Listings in duplicate groups    : 466
Redundant listings              : 340
Average confidence              : 0.9845
High-confidence groups          : 118
Medium-confidence groups        : 8
Ambiguous review candidates     : 54
Processing time                 : 0.7355s
```

## Generated Output Files

| File | Description |
|---|---|
| groups.csv | Mandatory output containing listing IDs and their assigned group IDs |
| report.json | Overall execution results and confidence statistics |
| group_details.csv | Detailed product groups, confidence scores, and matching explanations |
| review_candidates.csv | Uncertain product matches requiring further review |

The mandatory groups.csv contains exactly two columns:

```csv
id,group_id
```

All 500 original listing IDs appear exactly once.

## Testing

Run the automated tests using:

```bash
python -m pytest -v
```

Test result:

```text
16 passed
0 failed
```

The tests cover:

- Different word ordering and spelling mistakes.
- Promotional text removal.
- Specifications provided in product descriptions.
- Conflicting storage, RAM, colors, models, and sizes.
- Different battery capacities and pack quantities.
- Phone and accessory differentiation.
- Missing product attributes.
- Prevention of incorrect indirect grouping.
- Consistent results regardless of input order.
- Validation of all 500 output listing IDs.

## Design Note: Scaling to 20 Million Listings

The current implementation is designed for the provided 500-listing dataset. For a production marketplace handling 20 million listings and 100,000 new listings every day, I would extend the system using the following approach:

1. **Distributed data processing:** Use tools such as Kafka and Apache Spark to receive, clean, and normalize large volumes of product listings in parallel.

2. **Efficient candidate search:** Use brand, category, and product model indexes along with Elasticsearch or approximate nearest-neighbor search to retrieve relevant candidates instead of comparing millions of listings individually.

3. **Accurate hybrid matching:** Continue using text similarity, model agreement, and specification validation. Apply conflict checks before accepting matches to reduce incorrect product grouping.

4. **Incremental daily processing:** Match the 100,000 new daily listings against existing product groups and other new listings instead of processing the entire 20-million-listing dataset again.

5. **Scalable storage and parallel workers:** Store product groups in a scalable database and distribute matching tasks across multiple workers. Use transactional updates to maintain consistent group IDs and prevent conflicting updates.

6. **Monitoring and human review:** Track precision, recall, incorrect matches, missed duplicates, and confidence scores using manually verified samples. Send uncertain matches for human review and use the feedback to improve matching rules and thresholds.

## Assumptions and Limitations

- Renewed and refurbished products are grouped with the same underlying product configuration by default. Mixed-condition matches are flagged for review.
- Seller names and prices are not used as primary product identity attributes because different sellers may offer the same product at different prices.
- Color aliases are normalized where supported by the provided dataset.
- Attribute extraction rules are currently tailored to the supplied product categories and may require extension for new categories.
- No labeled ground-truth dataset was provided, so actual precision, recall, and matching accuracy cannot be measured.
- The proposed large-scale architecture has not been implemented or benchmarked.

## Future Improvements

- Support additional product categories and brands.
- Improve matching using verified product identifiers and semantic embeddings.
- Introduce a human review interface for uncertain matches.
- Support real-time and incremental listing processing.
- Evaluate matching quality using a labeled dataset.

## Conclusion

The Duplicate Listing Finder demonstrates how text preprocessing, fuzzy matching, TF-IDF, and product attribute validation can work together to solve a practical marketplace problem.

The system successfully processes all 500 listings, identifies 160 product groups, generates explainable matching results, and passes all 16 automated tests.

The solution prioritizes simplicity, accuracy of matching rules, explainability, and maintainability while providing a clear approach for future scalability.

## Author

**Shivanshu Tivari**

B.Tech — Computer Science and Engineering

GitHub: [Shivanshu-Tivari](https://github.com/Shivanshu-Tivari)