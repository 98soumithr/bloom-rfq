from __future__ import annotations

import re
from typing import Iterable


SPACE_RE = re.compile(r"\s+")


def clean(value: str | None) -> str | None:
    if value is None:
        return None
    text = SPACE_RE.sub(" ", str(value)).strip(" \t\r\n:;,-")
    return text or None


MATERIAL_TERMS = (
    "STAINLESS STEEL", "CAST BRONZE", "CAST ALUMINUM", "POLYCARBONATE", "ALABASTER",
    "POLYESTER CORD", "POWDERCOATED STEEL", "BRASS", "BRONZE", "COPPER",
    "STEEL", "ALUMINUM", "IRON", "CERAMIC", "PORCELAIN", "GLASS",
    "ACRYLIC", "RESIN", "WOOD", "MARBLE", "STONE", "LINEN", "FABRIC",
    "LEATHER", "ROPE", "RATTAN", "WICKER", "PLASTER", "CRYSTAL", "METAL",
)
FINISH_MODIFIERS = (
    "HAND-RUBBED", "HAND RUBBED", "ANTIQUE", "ANTIQUED", "BLACKENED",
    "BRUSHED", "POLISHED", "SATIN", "MATTE", "GLOSS", "TEXTURED",
    "PLATED", "PAINTED", "POWDERCOAT", "POWDER COAT", "PATINA",
    "NATURAL", "AGED", "OIL-RUBBED", "OIL RUBBED", "OXIDIZED",
)
COLOR_TERMS = (
    "BLACK", "WHITE", "GOLD", "SILVER", "YELLOW", "RED", "BLUE", "GREEN",
    "TERRA COTTA", "TERRACOTTA", "TAN", "BROWN", "BRONZE", "COPPER",
    "NICKEL", "BRASS", "CHROME", "OPAL", "CLEAR", "SMOKE", "SMOKED",
)


def _unique(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        value = clean(value) or ""
        if value and value not in result:
            result.append(value)
    return result


def split_material_finish(raw: str | None) -> dict[str, str | None]:
    text = clean(raw)
    if not text:
        return {"material": None, "finish": None, "shade": None, "cord_color": None}
    upper = text.upper()

    cord_color = None
    if "CORD" in upper and "COLOR" in upper:
        match = re.search(r"(?i)COLOR\s*:\s*([^;/\n]+(?:\s*/\s*[^;\n]+)?)", text)
        cord_color = clean(match.group(1)) if match else None

    shade = None
    shade_match = re.search(
        r"(?i)((?:WHITE|BLACK|FROSTED|OPAL|CLEAR|SMOKED?|LINEN|FABRIC)[ A-Z/-]{0,30}(?:SHADE|DIFFUSER|GLASS))\s*$",
        text,
    )
    if shade_match:
        shade = clean(shade_match.group(1))
        text_without_shade = clean(text[: shade_match.start()]) or text
    else:
        text_without_shade = text

    classified_upper = text_without_shade.upper()
    materials = _unique(term for term in MATERIAL_TERMS if re.search(rf"\b{re.escape(term)}\b", classified_upper))
    ambiguous_finish_metals = {"BRASS", "BRONZE", "COPPER"}
    explicit_metal_substrate = bool(re.search(r"(?i)\b(?:CAST|SOLID|METAL|BASE METAL)\b", text_without_shade))
    materials = [term for term in materials if term not in ambiguous_finish_metals or explicit_metal_substrate]
    if "POWDERCOATED STEEL" in materials and "STEEL" in materials:
        materials.remove("STEEL")
    if "CAST BRONZE" in materials and "BRONZE" in materials:
        materials.remove("BRONZE")
    if "CAST ALUMINUM" in materials and "ALUMINUM" in materials:
        materials.remove("ALUMINUM")
    if "STAINLESS STEEL" in materials and "STEEL" in materials:
        materials.remove("STEEL")

    finish_parts: list[str] = []
    with_match = re.match(r"(?i)^(.+?)\s+WITH\s+(.+)$", text_without_shade)
    if with_match and any(re.search(rf"\b{re.escape(term)}\b", with_match.group(1).upper()) for term in MATERIAL_TERMS):
        finish_parts.append(clean(with_match.group(2)) or "")
        finish_segments: list[str] = []
    else:
        finish_segments = re.split(r"\s*(?:&|/|\+|;)\s*", text_without_shade)
    for segment in finish_segments:
        segment_upper = segment.upper()
        has_modifier = any(mod in segment_upper for mod in FINISH_MODIFIERS)
        colors = [color for color in COLOR_TERMS if re.search(rf"\b{re.escape(color)}\b", segment_upper)]
        if has_modifier or colors:
            candidate = segment
            candidate = re.sub(r"(?i)\b(?:METAL|MATERIAL|BASE)\b", "", candidate)
            # A plain color applied to a named substrate should not repeat the
            # substrate in the Finish column ("yellow ceramic" -> "yellow").
            if not any(mod in segment_upper for mod in FINISH_MODIFIERS):
                for material_term in materials:
                    candidate = re.sub(rf"(?i)\b{re.escape(material_term)}\b", "", candidate)
            candidate = clean(candidate)
            if candidate:
                finish_parts.append(candidate)

    material = "; ".join(materials) or None
    finish = "; ".join(_unique(finish_parts)) or None

    if cord_color:
        finish = None
    if material and finish and material.upper() == finish.upper():
        finish = None
    return {"material": material, "finish": finish, "shade": shade, "cord_color": cord_color}


def normalize_quantity(raw: str | None) -> tuple[int | None, str]:
    text = clean(raw)
    if not text:
        return None, "absent"
    if re.search(r"\d\s*[?？]", text):
        return None, "ambiguous"
    if re.fullmatch(r"(?i)[IL|]\s*(?:EA|EACH)", text.replace(" ", "")):
        return 1, "confirmed"
    match = re.search(r"(?<!\d)(\d{1,3}(?:,\d{3})+|\d{1,6})(?!\d)", text)
    if not match:
        number_words = {
            "ONE": 1,
            "TWO": 2,
            "THREE": 3,
            "FOUR": 4,
            "FIVE": 5,
            "SIX": 6,
            "SEVEN": 7,
            "EIGHT": 8,
            "NINE": 9,
            "TEN": 10,
            "ELEVEN": 11,
            "TWELVE": 12,
        }
        word_match = re.search(
            rf"(?i)\b({'|'.join(number_words)})\b",
            text,
        )
        if not word_match:
            return None, "absent"
        return number_words[word_match.group(1).upper()], "confirmed"
    value = int(match.group(1).replace(",", ""))
    return (value if value > 0 else None), ("confirmed" if value > 0 else "absent")


def uppercase_export(value: object) -> object:
    return value.upper() if isinstance(value, str) else value
