"""Cascade proposer: char model first, ByT5 only when the char model is in doubt."""
from __future__ import annotations

import pytest

from sanskrit_analyzer.reader import read
from sanskrit_analyzer.reader.read import Hypothesis, fallback_reason, needs_fallback


def _w(surface: str, verified: bool = True) -> dict:
    return {"surface": surface, "verified": verified}


@pytest.mark.parametrize(
    ("words", "text", "min_cov", "want"),
    [
        ([_w("rAmaH"), _w("gacCati")], "rAmogacCati", 0.80, None),               # verified, covered
        ([_w("rAmaH"), _w("gacCati", False)], "rAmogacCati", 0.80, "unverified"),
        ([_w("rAmaH")], "rAmogacCati", 0.80, "coverage"),                        # a word dropped
        ([], "rAmogacCati", 0.80, "unverified"),                                 # nothing proposed
        ([_w("rAmaH"), _w("gacCati")], "rAmogacCati", 0.99, "coverage"),         # strict threshold
        ([_w("rAmaH", False)], "rAmogacCati", 0.80, "unverified"),               # checked before coverage
    ],
)
def test_needs_fallback(words, text, min_cov, want) -> None:
    assert fallback_reason(words, text, min_cov) == want
    assert needs_fallback(words, text, min_cov) is (want is not None)


FULL = [Hypothesis("rAmaH", "rAma", ""), Hypothesis("gacCati", "gam", "")]
DROPPED = FULL[:1]


@pytest.mark.parametrize(
    ("slm_hyps", "slm_verified", "want_calls", "want_label"),
    [
        (FULL, True, ["slm"], "cascade:slm"),                        # verified and covered
        (FULL, False, ["slm", "byt5"], "cascade+byt5[unverified]:byt5"),  # unverified word
        (DROPPED, True, ["slm", "byt5"], "cascade+byt5[coverage]:byt5"),  # low coverage
    ],
)
def test_cascade(monkeypatch, slm_hyps, slm_verified, want_calls, want_label) -> None:
    calls: list[str] = []
    outputs = {"slm": slm_hyps, "byt5": FULL}

    def propose(text, name):
        calls.append(name)
        return outputs[name], name

    def assemble(hyps):
        ok = slm_verified or hyps is FULL and calls[-1] == "byt5"
        return [{"surface": h.surface, "verified": ok} for h in hyps]

    monkeypatch.setattr(read, "_propose", propose)
    monkeypatch.setattr(read, "_assemble", assemble)
    monkeypatch.setattr(read, "normalize", lambda t: type("N", (), {"slp1": t})())
    monkeypatch.setattr(read, "CASCADE_MIN_COVERAGE", 0.80)
    monkeypatch.setattr(read, "split_is_licensed", lambda *_: type("L", (), {"ok": False})())
    words, label = read.read_words("rAmogacCati", "cascade")
    assert calls == want_calls and label == want_label
    assert [w["surface"] for w in words] == ["rAmaH", "gacCati"]


OTHER = [Hypothesis("rAmo", "rAma", ""), Hypothesis("gacCati", "gam", "")]


@pytest.mark.parametrize(
    ("proposer", "licensed", "want_label", "want_first"),
    [
        # byt5 scores higher but is unlicensed: the licensed slm split wins.
        ("best", {"slm"}, "best:slm", "rAmaH"),
        ("best", {"byt5"}, "best:byt5", "rAmo"),
        ("best", set(), "best:byt5", "rAmo"),                       # neither: ties go to ByT5
        ("best", {"slm", "byt5"}, "best:byt5", "rAmo"),             # both: existing ranking
        ("cascade", {"slm"}, "cascade+byt5[unverified]:slm", "rAmaH"),
        ("cascade", {"byt5"}, "cascade+byt5[unverified]:byt5", "rAmo"),
    ],
)
def test_licensed_split_ranks_first(monkeypatch, proposer, licensed, want_label, want_first) -> None:
    outputs = {"slm": FULL, "byt5": OTHER}
    cur: list[str] = []

    def propose(text, name):
        cur.append(name)
        return outputs[name], name

    def assemble(hyps):
        # slm is unverified (forces the cascade fallback) and scores lower than byt5.
        return [{"surface": h.surface, "verified": hyps is OTHER} for h in hyps]

    def lic(text, padas):
        name = "slm" if padas[0] == "rAmaH" else "byt5"
        return type("L", (), {"ok": name in licensed})()

    monkeypatch.setattr(read, "_propose", propose)
    monkeypatch.setattr(read, "_assemble", assemble)
    monkeypatch.setattr(read, "split_is_licensed", lic)
    monkeypatch.setattr(read, "normalize", lambda t: type("N", (), {"slp1": t})())
    words, label = read.read_words("rAmogacCati", proposer)
    assert label == want_label and words[0]["surface"] == want_first
