"""Pāṇini re-join validator (issue #75, phase A): rule-table joins and split licensing."""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import vidyut.prakriya

from sanskrit_analyzer.prakriya import sutra_index
from sanskrit_analyzer.reader import derive, sandhi
from sanskrit_analyzer.reader import read as read_mod
from sanskrit_analyzer.reader.sandhi import rejoin, split_is_licensed
from sanskrit_analyzer.vidyut_data import resolve_data_dir

BG_2_47 = ("karmaRyevADikAras te mA Palezu kadAcana | mA karmaPalaheturBUr mA te "
           "saNgo 'stv akarmaRi")
BG_2_47_PADAS = ("karmaRi eva aDikAraH te mA Palezu kadAcana | mA karmaPalahetuH BUH mA te "
                 "saNgaH astu akarmaRi").split()
BG_2_20 = ("na jAyate mriyate vA kadAcin nAyaM BUtvA BavitA vA na BUyaH | ajo nityaH "
           "SASvato 'yaM purARo na hanyate hanyamAne SarIre")
BG_2_20_PADAS = ("na jAyate mriyate vA kadAcit na ayaM BUtvA BavitA vA na BUyaH | ajaH nityaH "
                 "SASvataH ayaM purARaH na hanyate hanyamAne SarIre").split()
# Doubled-word fixture in the shape of Rām. 2.105.41 (the verse text is not in the repo).
RAMA_TEXT = "tvaM hi rAjA tvaM pitA"
RAMA_PADAS = ["tvam", "tvam", "hi", "rAjA", "tvam", "pitA"]
# BG 1.26 as the 2026-12-10 vidyut bench saw it: the gita pack writes pitṝn as पितृ़न्
# (ृ + nukta), so a U+093C byte reached derive_vakyas and panicked (#119).
BG_1_26 = "tatrApaSyatsTitAnpArTaH pitf\u093cnaTa pitAmahAn"
BG_1_26_PADAS = ["tatra", "apaSyat", "sTitAn", "pArTaH", "pitf\u093cn", "aTa", "pitAmahAn"]

#: (text, padas, licensed, a sūtra code cited by the matching join)
CASES = {
    "rAmaH gacCati": ("rAmo gacCati", ["rAmaH", "gacCati"], True, "6.1.113–114"),
    "tat SrutvA": ("tacCrutvA", ["tat", "SrutvA"], True, "8.4.40"),
    "tad hitam": ("tadDitam", ["tad", "hitam"], True, "8.4.62"),
    "saNgaH astu": ("saNgo'stu", ["saNgaH", "astu"], True, "6.1.113"),
    "punar api": ("punarapi", ["punar", "api"], True, "8.3.15"),
    "punaH api (r-stem)": ("punarapi", ["punaH", "api"], True, "8.4.68"),
    "rAmas calati": ("rAmaScalati", ["rAmas", "calati"], True, "8.3.34"),
    "BG 2.47 full": (BG_2_47, BG_2_47_PADAS, True, "6.1.113"),
    "BG 2.20 hanyate dropped": (BG_2_20, [p for p in BG_2_20_PADAS if p != "hanyate"], False, None),
    "non-SLP1 IAST pada": ("kṛṣṇaH gacCati", ["kṛṣṇaH", "gacCati"], False, None),
    "non-SLP1 Devanagari pada": ("rAmo kfzRa", ["rAmaH", "कृष्ण"], False, None),
    "BG 1.26 nukta pada (#119)": (BG_1_26, BG_1_26_PADAS, True, "6.1.101"),
    "Ram doubled tvam": (RAMA_TEXT, RAMA_PADAS, False, None),
}


needs_derive_vakyas = pytest.mark.skipif(
    not hasattr(vidyut.prakriya.Vyakarana, "derive_vakyas"),
    reason="installed vidyut has no Vyakarana.derive_vakyas",
)
#: CASES rows a backend is known to fail
XFAIL = {
    ("rules", "punaH api (r-stem)"): "the rule table reads every final H as s",
    ("vidyut", "punar api"): "licensed, but the vidyut trace has only 8.4.68, not 8.3.15",
}
BACKEND_CASES = [
    pytest.param(
        backend, *case, id=f"{backend}-{name}",
        marks=([needs_derive_vakyas] if backend == "vidyut" else []) + (
            [pytest.mark.xfail(reason=XFAIL[backend, name], strict=True)]
            if (backend, name) in XFAIL else []
        ),
    )
    for backend in sandhi.BACKENDS
    for name, case in CASES.items()
]


@pytest.mark.parametrize("backend,text,padas,ok,sutra", BACKEND_CASES)
def test_split_is_licensed(backend, text, padas, ok, sutra):
    lic = split_is_licensed(text, padas, backend=backend)
    assert lic.ok is ok
    if ok:
        # the rule table puts one citation first; vidyut lists the whole trace
        cited = {code for j in lic.rejoin.junctions if j.sutra
                 for code in (j.sutra.split()[:1] if backend == "rules" else j.sutra.split())}
        wanted = {sutra}
        if backend == "vidyut" and "–" in sutra:  # a range label; the trace cites one sūtra
            first, last = sutra.split("–")
            wanted = {first, f"{first.rsplit('.', 1)[0]}.{last}"}
        assert wanted & cited
        if backend == "vidyut":
            assert lic.unruled == ()
    else:
        assert lic.rejoin is None


@needs_derive_vakyas
@pytest.mark.parametrize("padas,surfaces", [
    (["tad", "hitam"], ["tadDitam", "tadhitam"]),
    (["tat", "SrutvA"], ["tacCrutvA", "tacSrutvA"]),
])
def test_vidyut_rejoin_keeps_optional_variants(padas, surfaces):
    assert sorted(r.surface for r in rejoin(padas, backend="vidyut")) == sorted(surfaces)


def test_vidyut_rejoin_dedupes_surfaces(monkeypatch, caplog):
    # faked joiner, so this also runs where derive_vakyas is absent
    calls = []

    class Fake:
        def derive_vakyas(self, padas):
            calls.append(padas)
            return [SimpleNamespace(text=t, history=[]) for t in ("ab", "ab", "ac")]

    monkeypatch.setattr(vidyut.prakriya, "Vyakarana", Fake)
    monkeypatch.setattr(vidyut.prakriya, "Pada", SimpleNamespace(from_text=str))
    monkeypatch.setattr(derive, "_vyakarana", Fake)
    assert [r.surface for r in rejoin(["a", "b"], backend="vidyut")] == ["ab", "ac"]
    # each final H is tried as s and r, and the combinations are capped
    calls.clear()
    rejoin(["aH", "bH"], backend="vidyut")
    assert calls == [["as", "bs"], ["as", "br"], ["ar", "bs"], ["ar", "br"]]
    calls.clear()
    monkeypatch.setattr(sandhi, "MAX_SURFACES", 3)
    rejoin(["aH", "bH"], backend="vidyut")
    assert len(calls) == 3
    assert "3 of 4" in caplog.text


def test_vidyut_panic_falls_back_to_rules_once(monkeypatch, caplog):
    class PanicException(BaseException):  # same name and base as pyo3_runtime.PanicException
        pass

    seen = []

    class Boom:
        def derive_vakyas(self, padas):
            seen.append(padas)
            raise exc

    monkeypatch.setattr(vidyut.prakriya, "Vyakarana", Boom)
    monkeypatch.setattr(vidyut.prakriya, "Pada", SimpleNamespace(from_text=str))
    monkeypatch.setattr(derive, "_vyakarana", Boom)
    monkeypatch.setattr(sandhi, "_warned_panic", False)
    padas = ["rAmaH", "gacCati"]
    exc = PanicException("index out of bounds")
    with caplog.at_level(logging.WARNING, logger=sandhi.__name__):
        assert rejoin(padas, backend="vidyut") == rejoin(padas)
        assert rejoin(padas, backend="vidyut") == rejoin(padas)
    assert len([r for r in caplog.records if r.name == sandhi.__name__]) == 1
    seen.clear()  # a non-SLP1 pada never reaches vidyut
    assert rejoin(["kṛṣṇaH", "gacCati"], backend="vidyut") == rejoin(["kṛṣṇaH", "gacCati"])
    assert seen == []
    for exc in (KeyboardInterrupt(), ValueError("x")):  # not panics: must propagate
        with pytest.raises(type(exc)):
            rejoin(padas, backend="vidyut")


def test_backend_falls_back_once_and_rejects_unknown(monkeypatch, caplog):
    monkeypatch.setattr(vidyut.prakriya, "Vyakarana", type("NoVakyas", (), {}))
    monkeypatch.setattr(sandhi, "_warned_no_derive_vakyas", False)
    padas = ["rAmaH", "gacCati"]
    with caplog.at_level(logging.WARNING, logger=sandhi.__name__):
        assert rejoin(padas, backend="vidyut") == rejoin(padas)
        assert split_is_licensed("rAmo gacCati", padas, backend="vidyut").ok
    assert [r.levelno for r in caplog.records if r.name == sandhi.__name__] == [logging.WARNING]
    with pytest.raises(ValueError, match="unknown sandhi backend"):
        rejoin(padas, backend="nope")


def test_rejoin_lists_every_rule_and_marks_verbatim():
    assert [r.surface for r in rejoin(["rAmaH", "gacCati"])] == ["rAmo gacCati"]
    verbatim = rejoin(["na", "jAyate"])[0].junctions[0]
    assert verbatim.rule is None and verbatim.sutra is None


def test_extra_rows_are_annotated_and_cite_real_sutras():
    path = Path(__file__).resolve().parents[2] / "sanskrit_analyzer/data/sandhi-rules-extra.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert rows
    for row in rows:
        assert row["category"] and row["sandhi_name"] and row["sutra"]
        if resolve_data_dir():
            assert sutra_index.get_index().lookup(row["sutra"].split()[0]) is not None


def test_read_sloka_carries_split_field(monkeypatch):
    def word(s):
        return {"surface": s, "verified": True, "source": "kosha", "index": 0}

    monkeypatch.setattr(read_mod, "read_words",
                        lambda text, proposer="byt5": ([word("rAmaH"), word("gacCati")], "test"))
    split = read_mod.read_sloka("rAmo gacCati")["split"]
    assert split == {"licensed": True, "unruled_junctions": 0, "sutras": ["6.1.113–114"]}
