"""
malay.py
--------
Malay words for the rules in grounding.py, so papers in Bahasa Melayu get the same
protection as English ones. The checker model (entail.py) was trained on English:
it sees most mistakes in Malay too, but not that "berkait dengan" is not
"menyebabkan", or that "mungkin" and "tidak" matter.
"""

import re

NEGATIONS = {"tidak", "tak", "tiada", "bukan", "tanpa", "belum", "gagal", "jarang"}
QUANTITY_HEDGES = {
    "sebahagian", "kebanyakan", "biasanya", "umumnya", "kadangkala", "sering",
    "kerap", "cenderung", "beberapa",
}
HEDGES = QUANTITY_HEDGES | {
    "mungkin", "barangkali", "kemungkinan", "berkemungkinan", "boleh", "berpotensi",
    "dijangka", "dijangkakan", "diramalkan", "mencadangkan", "dicadangkan",
    "dipercayai", "seolah-olah", "disyorkan", "disarankan",
}
CAUSAL = {
    "menyebabkan", "disebabkan", "mengakibatkan", "diakibatkan", "akibat", "punca",
    "berpunca", "kerana", "lantaran",
}
CORRELATIONAL = {
    "berkait", "berkaitan", "dikaitkan", "hubungan", "berhubung", "perkaitan", "korelasi",
}
EFFECT_VERBS = {
    "mengurangkan", "meningkatkan", "menurunkan", "menaikkan", "memperbaiki", "merendahkan",
}
STRONG = {
    "semua", "setiap", "seluruh", "paling", "terbaik", "hanya", "sentiasa", "selalu",
    "pertama", "membuktikan", "terbukti", "sepenuhnya",
}
ADVICE = r"perlu|harus|patut|wajar|hendaklah|disarankan|disyorkan|mesti|seharusnya|sepatutnya"

_COMMON = {
    "yang", "dan", "dengan", "dalam", "ini", "itu", "untuk", "pada", "adalah", "oleh",
    "daripada", "kepada", "telah", "antara", "bagi", "di", "ke", "dari", "kajian",
    "tidak", "terhadap", "secara", "lebih", "orang", "dapat",
}


# menggunakan, pembayaran, kewangan, mempengaruhi: built with both a prefix and a suffix
_BUILT = re.compile(r"(?:me|di|ber|pe|ter|ke)[a-z]{3,}(?:kan|an|nya|hi)")


def is_malay(text: str) -> bool:
    """True for a sentence in Malay (or Indonesian, where the same words work)."""
    words = re.findall(r"[a-z]+", str(text).lower())
    signs = sum(w in _COMMON or bool(_BUILT.fullmatch(w)) for w in words)
    return signs >= 2 and signs / len(words) >= 0.15
