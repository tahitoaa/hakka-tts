import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from hakka_g2p import G2PError, HakkaG2P, Syllable  # noqa: E402

g2p = HakkaG2P()


@pytest.mark.parametrize(
    "syl,expected",
    [
        ("ngai2", Syllable("ng", "ai", 2)),
        ("nai2", Syllable("n", "ai", 2)),
        ("hok6", Syllable("h", "ok", 6)),
        ("an1", Syllable("", "an", 1)),
        ("kon1", Syllable("k", "on", 1)),  # "on" ne doit pas devenir un booléen YAML
        ("ng2", Syllable("", "ng", 2)),
        ("NGIN2", Syllable("ng", "in", 2)),
    ],
)
def test_syllable(syl, expected):
    assert g2p.syllable(syl) == expected


def test_tokens_aligned():
    phones, tones = g2p.tokens("ngai2 hok6")
    assert phones == ["ng", "ai", "h", "ok"]
    assert tones == [2, 2, 6, 6]


@pytest.mark.parametrize("bad", ["ngai", "hok2", "ngai9", "xyz1"])
def test_errors(bad):
    with pytest.raises(G2PError):
        g2p.syllable(bad)


@pytest.mark.parametrize(
    "text,expected",
    [
        # Notation des corpus e_reo : tons en exposant, syllabes collées, hanzi
        ("a¹kiu¹ 阿舅", [Syllable("", "a", 1), Syllable("k", "iu", 1)]),
        ("sap⁵mi³ ngan³ 闪密眼",
         [Syllable("s", "ap", 5), Syllable("m", "i", 3), Syllable("ng", "an", 3)]),
        ("lao³chu³ da³ , 老鼠打，",
         [Syllable("l", "ao", 3), Syllable("ch", "u", 3), Syllable("d", "a", 3)]),
        ("sü⁴", [Syllable("s", "v", 4)]),
    ],
)
def test_ereo_notation(text, expected):
    assert g2p.syllables(text) == expected


def test_initiales_du_site():
    assert g2p.syllable("shit6") == Syllable("sh", "it", 6)
    assert g2p.syllable("wui2") == Syllable("w", "ui", 2)
    assert g2p.syllable("zhung1") == Syllable("zh", "ung", 1)
