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
