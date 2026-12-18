"""Data preprocessing and category-specific product attribute extraction.

This module normalizes marketplace listing text, corrects common typos,
removes promotional fluff, standardizes measurement units, and extracts
structured product identity attributes for deterministic entity resolution.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Optional

from rapidfuzz import fuzz

# Canonical known brands in the marketplace (extensible via dataset discovery)
CANONICAL_BRANDS: tuple[str, ...] = (
    "auralis",
    "clickr",
    "hydra",
    "kairo",
    "lumio",
    "nexa",
    "pristine",
    "shieldz",
    "snuggle",
    "trekline",
    "volta",
    "zentro",
    "zest",
)

# Explicit spelling corrections observed in marketplace listings and common variants
SPELLING_CORRECTIONS: dict[str, str] = {
    "smartphoen": "smartphone",
    "smartphne": "smartphone",
    "smatphone": "smartphone",
    "botle": "bottle",
    "botlle": "bottle",
    "earbudss": "earbuds",
    "earbud": "earbuds",
    "shoe": "shoes",
    "wireles": "wireless",
    "blutooth": "bluetooth",
    "headphone": "headphones",
    "auralisa": "auralis",
    "clickra": "clickr",
    "hydraa": "hydra",
    "kairoa": "kairo",
    "lumioa": "lumio",
    "nexaa": "nexa",
    "pristinea": "pristine",
    "shieldza": "shieldz",
    "snugglea": "snuggle",
    "treklinea": "trekline",
    "voltaa": "volta",
    "zentroa": "zentro",
    "zesta": "zest",
    "gray": "grey",
}

# Promotional phrases that never define product identity
PROMOTIONAL_PATTERNS: tuple[str, ...] = (
    r"\b100%\s*genuine\b",
    r"\basli\s+product\b",
    r"\bsealed\s+pack\b",
    r"\bbest\s+price\b",
    r"\bfast\s+delivery\b",
    r"\bbill\s*\+\s*warranty\b",
    r"\bbill\s+warranty\b",
    r"\bwith\s+1\s+year\s+warranty\b",
    r"\b1\s+year\s+warranty\b",
    r"\blatest\s+2026\s+model\b",
    r"\blatest\s+model\b",
    r"\boriginal\b",
    r"\bgenuine\b",
    r"\bsealed\b",
    r"\basli\b",
    r"\bwarranty\b",
)

# Condition keywords (captured as metadata, then stripped from product identity text)
CONDITION_PATTERN = re.compile(
    r"\b(?:certified\s+renewed|renewed|refurbished)\b", re.IGNORECASE
)

# Data-justified color normalization mapping (order matters: check multi-word first)
COLOR_ALIASES: dict[str, str] = {
    "midnight black": "black",
    "matte black": "black",
    "ocean blue": "blue",
    "sky blue": "light blue",
    "mint green": "green",
    "pink gold": "rose gold",
    "rose gold": "rose gold",
    "light blue": "light blue",
    "transparent": "transparent",
    "graphite": "graphite",
    "lavender": "lavender",
    "silver": "silver",
    "indigo": "indigo",
    "maroon": "maroon",
    "olive": "olive",
    "white": "white",
    "black": "black",
    "green": "green",
    "grey": "grey",
    "navy": "navy",
    "pink": "pink",
    "teal": "teal",
    "blue": "blue",
    "red": "red",
}

COLOR_REGEX = re.compile(
    r"\b(" + "|".join(sorted(COLOR_ALIASES.keys(), key=len, reverse=True)) + r")\b"
)

# Variant suffix tokens that distinguish product tiers/models
VARIANT_TOKENS: tuple[str, ...] = ("pro", "max", "lite", "slim", "plus", "ultra")

PRODUCT_TYPE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bsilicone\s+case\b|\bphone\s+case\b|\bshockproof\s+cover\b", "silicone case"),
    (r"\bsmartphone\b|\b5g\b", "smartphone"),
    (r"\bwireless\s+earbuds\b|\bearbuds\b", "earbuds"),
    (r"\bbluetooth\s+headphones\b|\bheadphones\b", "headphones"),
    (r"\bwireless\s+mouse\b|\bmouse\b", "mouse"),
    (r"\bpower\s*bank\b", "power bank"),
    (r"\binsulated\s+water\s+bottle\b|\bwater\s+bottle\b", "water bottle"),
    (r"\bsmartwatch\b", "smartwatch"),
    (r"\bfitness\s+band\b", "fitness band"),
    (r"\bwifi\s+led\s+bulb\b|\bled\s+bulb\b|\bsmartbulb\b", "led bulb"),
    (r"\bled\s+tv\b|\btv\b", "led tv"),
    (r"\bmixer\s+grinder\b|\bmixie\b", "mixer grinder"),
    (r"\binduction\s+cooktop\b|\binducook\b", "induction cooktop"),
    (r"\belectric\s+kettle\b|\bkettle\b", "electric kettle"),
    (r"\bair\s+fryer\b", "air fryer"),
    (r"\bbedsheet\b", "bedsheet"),
    (r"\blaptop\s+backpack\b|\bbackpack\b", "backpack"),
    (r"\brunning\s+shoes\b", "running shoes"),
)


@dataclass
class ProductAttributes:
    """Structured product identity attributes extracted from a listing."""

    brand: str
    category: str
    product_type: Optional[str] = None
    product_family: Optional[str] = None
    model_number: Optional[str] = None
    model_variant: str = "base"
    ram_gb: Optional[int] = None
    storage_gb: Optional[int] = None
    color: Optional[str] = None
    battery_mah: Optional[int] = None
    wattage_w: Optional[int] = None
    shoe_size_uk: Optional[str] = None
    watch_size_mm: Optional[int] = None
    volume_ml: Optional[int] = None
    bed_size: Optional[str] = None
    pack_qty: int = 1
    is_accessory: bool = False
    compatible_device: Optional[str] = None
    condition: str = "new_or_unspecified"
    material: Optional[str] = None
    extras: dict[str, Any] = field(default_factory=dict)

    def identity_summary(self) -> str:
        """Build a concise human-readable normalized product identity string."""
        parts = [self.brand]
        if self.is_accessory and self.compatible_device:
            parts.append(self.product_type or "accessory")
            parts.append(f"for {self.compatible_device}")
        else:
            if self.product_family:
                parts.append(self.product_family)
            if self.model_number:
                parts.append(self.model_number)
            if self.model_variant and self.model_variant != "base":
                parts.append(self.model_variant)
            if self.product_type and (
                not self.product_family
                or self.product_type
                not in {
                    "smartbulb",
                    "smartphone",
                }
            ):
                if self.product_type not in (self.product_family or ""):
                    parts.append(self.product_type)
        if self.ram_gb is not None and self.storage_gb is not None:
            parts.append(f"{self.ram_gb}gb/{self.storage_gb}gb")
        elif self.storage_gb is not None:
            parts.append(f"{self.storage_gb}gb")
        elif self.ram_gb is not None:
            parts.append(f"{self.ram_gb}gb ram")
        if self.battery_mah is not None:
            parts.append(f"{self.battery_mah}mah")
        if self.wattage_w is not None:
            parts.append(f"{self.wattage_w}w")
        if self.volume_ml is not None:
            parts.append(f"{self.volume_ml}ml")
        if self.watch_size_mm is not None:
            parts.append(f"{self.watch_size_mm}mm")
        if self.shoe_size_uk is not None:
            parts.append(f"uk {self.shoe_size_uk}")
        if self.bed_size is not None:
            parts.append(self.bed_size)
        if self.color is not None:
            parts.append(self.color)
        if self.pack_qty > 1:
            parts.append(f"pack of {self.pack_qty}")
        return " ".join(parts)


@dataclass
class PreprocessedListing:
    """Container for raw listing metadata, normalized text, and extracted attributes."""

    listing_id: str
    seller: str
    raw_brand: str
    raw_category: str
    raw_title: str
    raw_details: str
    price: float
    clean_text: str
    identity_text: str
    attributes: ProductAttributes


def normalize_unicode_and_basic(text: str) -> str:
    """Normalize Unicode, lowercase, and preserve meaningful numeric separators."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", str(text)).lower()
    # Replace emojis and non-ASCII symbols with spaces
    norm = re.sub(r"[^\x00-\x7f]+", " ", norm)
    # Protect decimal points between digits (e.g. 1.2l, 1.8l) before punctuation cleanup
    norm = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", norm)
    # Replace punctuation separators with spaces (keep + and / for RAM/Storage parsing first)
    norm = re.sub(r"[|,;:()\[\]{}\.\-_!?\"'`~]+", " ", norm)
    norm = norm.replace("<DOT>", ".")
    return re.sub(r"\s+", " ", norm).strip()


def normalize_brand(raw_brand: str, known_brands: tuple[str, ...] = CANONICAL_BRANDS) -> str:
    """Normalize brand string and recover from minor spelling errors."""
    b = normalize_unicode_and_basic(raw_brand)
    if not b:
        return ""
    if b in SPELLING_CORRECTIONS:
        b = SPELLING_CORRECTIONS[b]
    if b in known_brands:
        return b
    # Fuzzy recovery for minor unseen typos (e.g. 'nexxa' -> 'nexa')
    best_brand = b
    best_score = 0.0
    for cand in known_brands:
        score = fuzz.ratio(b, cand)
        if score > best_score:
            best_score = score
            best_brand = cand
    if best_score >= 82.0:
        return best_brand
    return b


def normalize_category(raw_category: str) -> str:
    """Normalize category name."""
    c = normalize_unicode_and_basic(raw_category)
    return re.sub(r"\s+", " ", c).strip()


def apply_spelling_corrections(text: str, known_brands: tuple[str, ...] = CANONICAL_BRANDS) -> str:
    """Correct known marketplace spelling mistakes and minor brand typos in tokens."""
    tokens = text.split()
    fixed: list[str] = []
    for tok in tokens:
        if tok in SPELLING_CORRECTIONS:
            fixed.append(SPELLING_CORRECTIONS[tok])
            continue
        # Fuzzy recover unknown brand-like alphabetic tokens (>= 5 chars)
        if tok.isalpha() and len(tok) >= 5 and tok not in known_brands:
            matched_brand = None
            for b in known_brands:
                if abs(len(tok) - len(b)) <= 1 and fuzz.ratio(tok, b) >= 88.0:
                    matched_brand = b
                    break
            if matched_brand:
                fixed.append(matched_brand)
                continue
        fixed.append(tok)
    return " ".join(fixed)


def normalize_units(text: str) -> str:
    """Standardize units (GB, mAh, mm, ml/L, Watt) and separators."""
    t = text
    # Convert 6gb + 128gb or 6gb/128gb -> 6gb 128gb
    t = re.sub(r"[+/]", " ", t)
    t = re.sub(r"\b(\d+)\s*gb\b", r"\1gb", t)
    t = re.sub(r"\b(\d+)\s*mah\b", r"\1mah", t)
    t = re.sub(r"\b(\d+)\s*mm\b", r"\1mm", t)
    t = re.sub(r"\b(\d+)\s*ml\b", r"\1ml", t)
    t = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:litres|litre|liters|liter|l)\b", r"\1l", t)
    t = re.sub(r"\b(\d+)\s*(?:watts|watt|w)\b", r"\1w", t)
    return re.sub(r"\s+", " ", t).strip()


def strip_promotional_phrases(text: str) -> str:
    """Remove marketing and promotional phrases irrelevant to product identity."""
    t = text
    for pat in PROMOTIONAL_PATTERNS:
        t = re.sub(pat, " ", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()


def preprocess_text(
    title: str,
    details: str = "",
    known_brands: tuple[str, ...] = CANONICAL_BRANDS,
) -> tuple[str, str, str]:
    """Clean and combine title and details.

    Returns:
        (clean_text_with_condition, identity_text_without_condition, condition_label)
    """
    combined = f"{title or ''} {details or ''}".strip()
    norm = normalize_unicode_and_basic(combined)
    norm = normalize_units(norm)
    norm = apply_spelling_corrections(norm, known_brands=known_brands)
    norm = strip_promotional_phrases(norm)

    condition = (
        "renewed" if CONDITION_PATTERN.search(norm) else "new_or_unspecified"
    )
    identity_text = CONDITION_PATTERN.sub(" ", norm)
    identity_text = re.sub(r"\s+", " ", identity_text).strip()
    return norm, identity_text, condition


def _extract_ram_storage(text: str) -> tuple[Optional[int], Optional[int]]:
    """Extract RAM and storage capacity in GB."""
    ram_gb: Optional[int] = None
    storage_gb: Optional[int] = None

    ram_match = re.search(r"\b(\d+)gb\s+ram\b", text)
    if ram_match:
        ram_gb = int(ram_match.group(1))

    storage_match = re.search(r"\b(\d+)gb\s+storage\b", text)
    if storage_match:
        storage_gb = int(storage_match.group(1))

    # Fallback: parse standalone XGB tokens using standard mobile tiers
    gb_values = [int(m) for m in re.findall(r"\b(\d+)gb\b", text)]
    for val in gb_values:
        if val <= 24 and ram_gb is None:
            ram_gb = val
        elif val >= 32 and storage_gb is None:
            storage_gb = val

    return ram_gb, storage_gb


def _extract_volume_ml(text: str) -> Optional[int]:
    """Extract capacity/volume normalized to milliliters."""
    ml_match = re.search(r"\b(\d+)ml\b", text)
    if ml_match:
        return int(ml_match.group(1))
    l_match = re.search(r"\b(\d+(?:\.\d+)?)l\b", text)
    if l_match:
        return int(round(float(l_match.group(1)) * 1000))
    return None


def _extract_pack_qty(text: str) -> int:
    """Extract pack quantity (default 1). Ignores item parts like '2 pillow covers'."""
    m = re.search(r"\b(?:pack|combo\s+set|set)\s+of\s+(\d+)\b", text)
    if m:
        return int(m.group(1))
    m2 = re.search(r"\b(\d+)\s*pack\b", text)
    if m2:
        return int(m2.group(1))
    return 1


def _extract_color(text: str) -> Optional[str]:
    """Extract and normalize color description using data-justified aliases."""
    m = COLOR_REGEX.search(text)
    if not m:
        return None
    raw_color = m.group(1)
    return COLOR_ALIASES.get(raw_color, raw_color)


def _extract_product_type(text: str, category: str) -> Optional[str]:
    """Identify the canonical product type noun."""
    for pat, label in PRODUCT_TYPE_PATTERNS:
        if re.search(pat, text):
            return label
    if category == "mobile accessories":
        return "silicone case"
    return None


def _extract_model_info(
    text: str, brand: str, is_accessory: bool
) -> tuple[Optional[str], Optional[str], str, Optional[str]]:
    """Extract (product_family, model_number, model_variant, compatible_device)."""
    if is_accessory:
        comp_match = re.search(
            r"\bcompatible\s+with\s+([a-z]+\s+(?:note\s+\d+|p\d+|z\d+s?)(?:\s+pro|\s+max|\s+lite|\s+plus)?)",
            text,
        )
        compatible_device = comp_match.group(1).strip() if comp_match else None
        return "silicone case", None, "base", compatible_device

    family: Optional[str] = None
    model_number: Optional[str] = None
    variant = "base"

    # Detect variant suffix tokens
    for v in VARIANT_TOKENS:
        if re.search(rf"\b{v}\b", text):
            variant = v
            break

    # Smartphones: Nexa Note 11 [Pro], Nexa P7 [Pro], Nexa P8, Zentro Z5 / Z5s / Z6
    m = re.search(r"\bnote\s+(\d+)\b", text)
    if m:
        return "note", m.group(1), variant, None

    m = re.search(r"\bp(\d+)\b", text)
    if m:
        return "p", m.group(1), variant, None

    m = re.search(r"\bz(\d+)(s)?\b", text)
    if m:
        if m.group(2):
            variant = "s"
        return "z", m.group(1), variant, None

    # Wearables: Fit 2 [Max], Fit 3, Band 5
    m = re.search(r"\b(fit|band)\s+(\d+)\b", text)
    if m:
        return m.group(1), m.group(2), variant, None

    # Audio: Buds 3 [Lite], Buds 4, Bass 500/700
    m = re.search(r"\b(buds|bass)\s+(\d+)\b", text)
    if m:
        return m.group(1), m.group(2), variant, None

    # Electronics: Clickr M200/M300, Volta PowerGo [Slim], Lumio SmartBulb, Lumio Vision 32/43/55
    m = re.search(r"\bm(\d{3})\b", text)
    if m:
        return "m", m.group(1), variant, None

    if re.search(r"\bpowergo\b", text):
        return "powergo", None, variant, None

    if re.search(r"\bsmartbulb\b", text):
        return "smartbulb", None, variant, None

    m = re.search(r"\bvision\s+(\d+)\b", text)
    if m:
        return "vision", m.group(1), variant, None

    # Bags & Footwear: Voyager 35/45, Runner 4/5, Trail 2
    m = re.search(r"\b(voyager|runner|trail)\s+(\d+)\b", text)
    if m:
        return m.group(1), m.group(2), variant, None

    # Kitchen: Mixie Pro/Lite, QuickBoil, InduCook, Crisp
    if re.search(r"\bmixie\b", text):
        return "mixie", None, variant, None
    if re.search(r"\bquickboil\b", text):
        return "quickboil", None, variant, None
    if re.search(r"\binducook\b", text):
        return "inducook", None, variant, None
    if re.search(r"\bcrisp\b", text):
        return "crisp", None, variant, None

    # Home: Hydra Steel Bottle, Snuggle Cotton Classic
    if re.search(r"\bwater\s+bottle\b", text) or brand == "hydra":
        return "insulated bottle", None, variant, None
    if re.search(r"\bcotton\s+classic\b", text) or re.search(r"\bbedsheet\b", text):
        return "cotton classic", None, variant, None

    return family, model_number, variant, None


def extract_attributes(
    raw_brand: str,
    raw_category: str,
    identity_text: str,
    condition: str,
) -> ProductAttributes:
    """Extract structured category-specific product attributes from cleaned text."""
    brand = normalize_brand(raw_brand)
    if not brand:
        # Recover brand from text if brand column is missing
        for tok in identity_text.split():
            if tok in CANONICAL_BRANDS:
                brand = tok
                break

    category = normalize_category(raw_category)
    is_accessory = (
        category == "mobile accessories"
        or bool(re.search(r"\b(?:silicone\s+case|phone\s+case|compatible\s+with)\b", identity_text))
    )

    product_type = _extract_product_type(identity_text, category)
    family, model_number, variant, compatible_device = _extract_model_info(
        identity_text, brand=brand, is_accessory=is_accessory
    )

    ram_gb, storage_gb = _extract_ram_storage(identity_text)
    color = _extract_color(identity_text)

    bat_match = re.search(r"\b(\d+)mah\b", identity_text)
    battery_mah = int(bat_match.group(1)) if bat_match else None

    watt_match = re.search(r"\b(\d+)w\b", identity_text)
    wattage_w = int(watt_match.group(1)) if watt_match else None

    shoe_match = re.search(r"\buk\s*(\d+(?:\.\d+)?)\b", identity_text)
    shoe_size_uk = shoe_match.group(1) if shoe_match else None

    watch_match = re.search(r"\b(\d{2})mm\b", identity_text)
    watch_size_mm = int(watch_match.group(1)) if watch_match else None

    volume_ml = _extract_volume_ml(identity_text)

    bed_match = re.search(r"\b(single|double|queen|king)\b", identity_text)
    bed_size = bed_match.group(1) if bed_match and (category == "home" or "bedsheet" in identity_text) else None

    pack_qty = _extract_pack_qty(identity_text)

    material_match = re.search(r"\b(steel|cotton|silicone)\b", identity_text)
    material = material_match.group(1) if material_match else None

    return ProductAttributes(
        brand=brand,
        category=category,
        product_type=product_type,
        product_family=family,
        model_number=model_number,
        model_variant=variant,
        ram_gb=ram_gb,
        storage_gb=storage_gb,
        color=color,
        battery_mah=battery_mah,
        wattage_w=wattage_w,
        shoe_size_uk=shoe_size_uk,
        watch_size_mm=watch_size_mm,
        volume_ml=volume_ml,
        bed_size=bed_size,
        pack_qty=pack_qty,
        is_accessory=is_accessory,
        compatible_device=compatible_device,
        condition=condition,
        material=material,
    )


def preprocess_listing(row: dict[str, Any]) -> PreprocessedListing:
    """Preprocess a single listing record into normalized text and structured attributes."""
    listing_id = str(row.get("id", "")).strip()
    seller = str(row.get("seller", "")).strip()
    raw_brand = "" if row.get("brand") is None else str(row.get("brand")).strip()
    raw_category = "" if row.get("category") is None else str(row.get("category")).strip()
    raw_title = "" if row.get("title") is None else str(row.get("title")).strip()
    raw_details = "" if row.get("details") is None else str(row.get("details")).strip()
    if raw_details.lower() == "nan":
        raw_details = ""
    if raw_brand.lower() == "nan":
        raw_brand = ""
    if raw_category.lower() == "nan":
        raw_category = ""

    raw_price = row.get("price", 0.0)
    try:
        price = float(raw_price) if raw_price == raw_price else 0.0
    except (TypeError, ValueError):
        price = 0.0

    clean_text, identity_text, condition = preprocess_text(raw_title, raw_details)
    attrs = extract_attributes(raw_brand, raw_category, identity_text, condition)

    # Ensure brand is present in identity_text so brand-omitted titles compare fairly
    if attrs.brand and attrs.brand not in identity_text.split():
        identity_text = f"{attrs.brand} {identity_text}".strip()

    return PreprocessedListing(
        listing_id=listing_id,
        seller=seller,
        raw_brand=raw_brand,
        raw_category=raw_category,
        raw_title=raw_title,
        raw_details=raw_details,
        price=price,
        clean_text=clean_text,
        identity_text=identity_text,
        attributes=attrs,
    )
