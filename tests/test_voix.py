"""Service de voix (vercel_voix/server.py) : seules les adresses signées par le site passent."""
import sys
from pathlib import Path
from urllib.parse import urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vercel_voix"))
import server  # noqa: E402

TEXT, EXP = "ngai² hok⁶", "1800000000"
SIG = "0fcb3d19df9efb988d3f63a84699bd994e4cca735d865907998a6fddd88b6522"
GOOD = {"texte": TEXT, "vitesse": "1.00", "exp": EXP, "sig": SIG}


def ask(now=1_799_999_999, extra="", **changes):
    return server.signed(urlencode({**GOOD, **changes}) + extra, "cle", now)


def test_valeur_temoin_partagee_avec_le_site():
    """La même valeur est vérifiée dans hakka-tahiti (test_synthese.py)."""
    assert server.signature("cle", TEXT, "1.00", EXP) == SIG


def test_adresse_signee_acceptee():
    assert ask() == GOOD


def test_adresses_refusees():
    assert ask(now=1_800_000_000) is None  # périmée
    assert ask(texte="ngai² hok⁵") is None
    assert ask(vitesse="0.50") is None
    assert ask(exp="1900000000") is None
    assert ask(sig="é") is None
    assert ask(extra="&x=1") is None
    assert ask(extra="&sig=" + SIG) is None
    assert server.signed("", "cle", 0) is None


def test_le_modele_n_est_pas_charge_a_l_import():
    assert server.model.cache_info().currsize == 0
