"""Tests for the Malay words in the rules (malay.py)."""

import pytest

from grounding import supported
from malay import is_malay

YES = lambda premise, statement: (0.999, 0.0)  # noqa: E731


@pytest.mark.parametrize("text,malay", [
    ("Kebanyakan syarikat kecil gagal memenuhi syarat pinjaman bank.", True),
    ("Peniaga kecil jarang menggunakan pembayaran digital.", True),
    ("The median European member mentioned a mental model.", False),
    ("Persian and Kenyan samples differed in this study.", False),
    ("", False),
])
def test_is_malay(text, malay):
    assert is_malay(text) is malay


@pytest.mark.parametrize("claim,source", [
    ("Media sosial menyebabkan kemurungan remaja.", "Media sosial berkait dengan kemurungan remaja."),
    ("Latihan ini mengurangkan tekanan kerja.", "Latihan ini mungkin mengurangkan tekanan kerja."),
    ("Kaedah ini meningkatkan pencapaian pelajar.", "Kaedah ini tidak meningkatkan pencapaian pelajar."),
    ("Semua responden bersetuju dengan dasar ini.", "Kebanyakan responden bersetuju dengan dasar ini."),
    ("Kajian lanjut melibatkan sampel yang besar.", "Kajian lanjut perlu melibatkan sampel yang besar."),
])
def test_the_rules_say_no_in_malay_even_if_the_model_says_yes(claim, source):
    assert not supported(claim, [source], judge=YES)


def test_an_honest_malay_rewording_is_fine():
    assert supported("Tekanan kerja mungkin berkurang dengan latihan ini.",
                     ["Latihan ini mungkin mengurangkan tekanan kerja."], judge=YES)
