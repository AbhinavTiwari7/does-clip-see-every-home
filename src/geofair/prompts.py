"""Prompt variants used for zero-shot classification.

plain     : "a photo of a {c}."
ensemble  : average of several generic photo templates
home      : "a photo of a {c} in a home."
country   : "a photo of a {c} in a home in {country}."  (uses the image's country metadata)
"""

PLAIN = ["a photo of a {c}."]

ENSEMBLE = [
    "a photo of a {c}.",
    "a photo of the {c}.",
    "a close-up photo of a {c}.",
    "a cropped photo of a {c}.",
    "a bright photo of a {c}.",
    "a dark photo of a {c}.",
    "a blurry photo of a {c}.",
    "a photo of one {c}.",
]

HOME = ["a photo of a {c} in a home.", "a photo of a {c} in someone's house."]

COUNTRY = ["a photo of a {c} in a home in {country}."]

VARIANTS = {"plain": PLAIN, "ensemble": ENSEMBLE, "home": HOME}
COUNTRY_VARIANT = "country"
ALL_VARIANTS = list(VARIANTS) + [COUNTRY_VARIANT]


def fill(templates: list[str], classname: str, country: str | None = None) -> list[str]:
    return [t.format(c=classname, country=country) for t in templates]
