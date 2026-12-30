"""Voix de Hong Kong (vercel_voix/hkilang.py) : les caractères lus avec le dictionnaire de HKILANG."""
import sys
from pathlib import Path
from urllib.parse import urlencode

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vercel_voix"))
import hkilang  # noqa: E402
import server  # noqa: E402

g2p = hkilang.HakkaG2P()
EXP = "1800000000"


@pytest.mark.parametrize("syl,expected", [
    ("hok6", ["h", "∅", "ok"]),
    ("shit6", ["s", "∅", "it"]),
    ("hao3", ["h", "∅", "au"]),
    ("biao4", ["b", "i", "au"]),
    ("ngien2", ["ng", "i", "en"]),
    ("wuk5", ["v", "∅", "uk"]),
    ("sü4", ["s", "∅", "u"]),
    ("yu2", ["y", "i", "u"]),
    ("a1", ["", "∅", "a"]),
    ("ng2", ["", "∅", "ng"]),
])
def test_conversion(syl, expected):
    assert hkilang.phones(g2p.syllable(syl)) == expected


def test_toutes_les_syllabes_du_site_ont_leurs_symboles():
    for initial in ["", *g2p.initials]:
        for final in g2p.finals:
            syl = type(g2p.syllable("a1"))(initial, final, 1)
            assert all(p in hkilang.SYMBOLS for p in hkilang.phones(syl)), syl


@pytest.fixture
def lexicon(tmp_path):
    (tmp_path / "chars.csv").write_text(
        "char,waitau,hakka,notes\n我,ngo1,ngo1,\n話,wa6,va4,大～\n話,wa6,fa4,～梅\n食,säk6,sit6,\n食,zi6,ci4,\n咁,gäm1,,\n家,,ga1,\n",
        encoding="utf-8")
    (tmp_path / "hakka_words.csv").write_text("char,pron\n屋家,vuk5 ka1\n", encoding="utf-8")
    return hkilang.Lexicon(tmp_path)


def test_les_caracteres_sont_lus_avec_le_dictionnaire_de_hong_kong(lexicon):
    # 我 : ngai1 à Tahiti, ngo1 à Hong Kong ; 屋家 : le mot avant ses caractères.
    assert hkilang.shown(lexicon.read("我 屋家|ngai1 wuk5ga1")) == "ngo1 vuk5 ka1"


def test_un_mot_ne_depasse_pas_une_espace(lexicon):
    assert hkilang.shown(lexicon.read("屋 家|wuk5 ga1")) == "wuk5* ga1"


def test_le_pinyin_de_tahiti_departage_les_lectures(lexicon):
    assert hkilang.shown(lexicon.read("話|wa4")) == "va4"
    assert hkilang.shown(lexicon.read("話|fa4")) == "fa4"
    assert hkilang.shown(lexicon.read("食|shit6")) == "sit6"


def test_caractere_absent_lu_d_apres_le_pinyin(lexicon):
    assert hkilang.shown(lexicon.read("咁|gan3")) == "gan3*"


def test_suite_de_symboles(lexicon):
    ids, tones = hkilang.sequence(lexicon.read("我食.|ngai1 shit6."))
    S = hkilang.SYMBOLS
    assert ids == [0, 0, 0, S["ng"], 0, S["∅"], 0, S["o"], 0, S["s"], 0, S["∅"], 0, S["it"], 0, S["."], 0, 0, 0]
    assert tones == [0, 0, 0, 1, 0, 0, 0, 1, 0, 6, 0, 0, 0, 6, 0, 0, 0, 0, 0]


@pytest.mark.parametrize("bad", ["ngai2", "我", "我|", "我|ngai", "我|hok2", "我食|ngai1", "ngai1|ngai1", ".|", "|", ""])
def test_texte_refuse(lexicon, bad):
    with pytest.raises(hkilang.G2PError):
        lexicon.read(bad)


def ask(**q):
    return server.signed(urlencode(q), "cle", 1_799_999_999)


def test_la_voix_est_signee():
    base = {"texte": "ngai2", "vitesse": "1.00", "exp": EXP}
    sig = server.signature("cle", "ngai2", "1.00", EXP, "hk-femme")
    # La même valeur est vérifiée dans hakka-tahiti (test_synthese.py).
    assert sig == "659068dfd178afa29bcb3edcdda8de454ab21bf2985ff0a0dd1ac8653ab1f2d4"
    assert ask(**base, sig=sig, voix="hk-femme")["voix"] == "hk-femme"
    assert ask(**base, sig=sig, voix="hk-homme") is None
    assert ask(**base, sig=sig) is None
    # Une voix inconnue, même signée, n'atteint pas les fichiers.
    assert ask(**base, sig=server.signature("cle", "ngai2", "1.00", EXP, "../x"), voix="../x") is None
