"""Minimal vowel sandhi for re-joining split words (6.1.77, 6.1.87-88, 6.1.101)."""
from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice, product
from math import prod
from pathlib import Path

logger = logging.getLogger(__name__)

# Vowel sandhi at a compound-member boundary: (last of left, first of right) -> joined.
_SAVARNA = {"a": "A", "i": "I", "u": "U", "f": "F"}
_SHORT = {"A": "a", "I": "i", "U": "u", "F": "f"}
_GUNA_VRDDHI = {"i": "e", "u": "o", "f": "ar", "e": "E", "E": "E", "o": "O", "O": "O"}
_YAN = {"i": "y", "u": "v", "f": "r"}
_VOWELS = set("aAiIuUfFeEoO")


def vowel_join(left: str, right: str) -> str:
    """Join two compound members with the common vowel sandhi rules."""
    if not left or not right or left[-1] not in _VOWELS or right[0] not in _VOWELS:
        return left + right
    x, y = _SHORT.get(left[-1], left[-1]), _SHORT.get(right[0], right[0])
    head, tail = left[:-1], right[1:]
    if x == y and x in _SAVARNA:            # 6.1.101 akaH savarRe dIrghaH
        return head + _SAVARNA[x] + tail
    if x == "a" and y in _GUNA_VRDDHI:       # 6.1.87 Ad guRaH, 6.1.88 vfdDir eci
        return head + _GUNA_VRDDHI[y] + tail
    if x in _YAN:                            # 6.1.77 iko yaR aci
        return head + _YAN[x] + right
    return left + right


# --- Rule-table re-join and split validation (issue #75, phase A) -----------------
_DATA = Path(__file__).resolve().parent.parent / "data"
_RULE_FILES = ("sandhi-rules-full.csv", "sandhi-rules-extra.csv")
MAX_SURFACES = 512  # cap on partial joins kept per junction, so output cannot explode


BACKENDS = ("rules", "vidyut")
_warned_no_derive_vakyas = False
_warned_non_slp1 = False
_warned_panic = False
# SLP1 letters, plus the avagraha, anunasika and danda marks the readers pass through.
_SLP1_PADA = re.compile(r"[A-Za-z~'|]+")
_NOT_PANICS = (KeyboardInterrupt, SystemExit, GeneratorExit)


@dataclass(frozen=True)
class Junction:
    """One pada boundary: the rule row used, or ``rule=None`` for a verbatim join.

    The vidyut backend does not report boundaries: it gives one junction for the whole
    join (``first`` is all the padas, ``second`` is empty, ``rule="vidyut"``).
    """
    first: str
    second: str
    result: str
    sutra: str | None
    rule: str | None


@dataclass(frozen=True)
class Rejoin:
    """A licensed surface and the junction choices that produced it."""
    surface: str
    junctions: tuple[Junction, ...]


@dataclass(frozen=True)
class Licence:
    """Verdict of ``split_is_licensed``: ``rejoin`` is the matching join, if any."""
    ok: bool
    rejoin: Rejoin | None
    unruled: tuple[Junction, ...]


@lru_cache(maxsize=1)
def _rules() -> dict[str, tuple[dict[str, str], ...]]:
    """Rule rows from both CSVs, indexed by the last letter of ``first_slp1``."""
    by_last: dict[str, list[dict[str, str]]] = {}
    for name in _RULE_FILES:
        with (_DATA / name).open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["first_slp1"] and row["second_slp1"]:
                    by_last.setdefault(row["first_slp1"][-1], []).append(row)
    return {k: tuple(v) for k, v in by_last.items()}


def _options(left: str, right: str, left_room: int, right_room: int):
    """Yield (cut_left, text, cut_right, junction) for each rule row fitting the junction.

    A final visarga on ``left`` matches as ``s``. ``left_room`` / ``right_room`` are the
    letters of each pada not already consumed by a neighbouring junction.
    """
    norm = left[:-1] + "s" if left.endswith("H") else left
    seen = set()
    for row in _rules().get(norm[-1:], ()):
        f, s = row["first_slp1"], row["second_slp1"]
        if len(f) > left_room or len(s) > right_room:
            continue
        if norm.endswith(f) and right.startswith(s) and (f, s, row["result_slp1"]) not in seen:
            seen.add((f, s, row["result_slp1"]))
            yield (norm, len(f), row["result_slp1"], len(s),
                   Junction(f, s, row["result_slp1"], row["sutra"], row["sandhi_name"]))


def _has_derive_vakyas() -> bool:
    """True when the installed vidyut can join padas; logs once when it cannot."""
    global _warned_no_derive_vakyas
    from vidyut.prakriya import Vyakarana

    if hasattr(Vyakarana, "derive_vakyas"):
        return True
    if not _warned_no_derive_vakyas:
        logger.warning("vidyut has no Vyakarana.derive_vakyas; using the rules sandhi backend")
        _warned_no_derive_vakyas = True
    return False


def _vidyut_rejoin(padas: list[str]) -> list[Rejoin]:
    """Join padas with vidyut; one result per distinct surface (no spaces or avagraha).

    A final visarga stands for ``s`` or ``r`` and vidyut keeps ``H`` as written, so
    every s/r combination is derived, up to ``MAX_SURFACES`` combinations.
    """
    from vidyut.prakriya import Pada, Source

    from sanskrit_analyzer.reader.derive import _vyakarana

    options = [(p[:-1] + "s", p[:-1] + "r") if p.endswith("H") else (p,) for p in padas]
    total = prod(map(len, options))
    if total > MAX_SURFACES:
        logger.warning("vidyut sandhi: trying %d of %d visarga s/r combinations",
                       MAX_SURFACES, total)
    out: dict[str, Rejoin] = {}
    for combo in islice(product(*options), MAX_SURFACES):
        for p in _vyakarana().derive_vakyas([Pada.from_text(x) for x in combo]):
            codes = dict.fromkeys(s.code for s in p.history if s.source == Source.Ashtadhyayi)
            junctions = ()
            if len(padas) > 1:
                junctions = (Junction(" ".join(padas), "", p.text,
                                      " ".join(codes) or None, "vidyut"),)
            out.setdefault(p.text, Rejoin(p.text, junctions))
    return list(out.values())


def _vidyut_rejoin_safe(padas: list[str]) -> list[Rejoin] | None:
    """``_vidyut_rejoin``, or None when vidyut cannot take these padas.

    None means: a pada is not SLP1 (vidyut's Rust side indexes a 128-entry table by
    byte and panics), or vidyut panicked. Each case logs once per process.
    """
    global _warned_non_slp1, _warned_panic
    if not all(_SLP1_PADA.fullmatch(p) for p in padas):
        if not _warned_non_slp1:
            logger.warning("vidyut sandhi: non-SLP1 pada %r; using the rules sandhi backend",
                           next(p for p in padas if not _SLP1_PADA.fullmatch(p)))
            _warned_non_slp1 = True
        return None
    try:
        return _vidyut_rejoin(padas)
    except BaseException as exc:  # pyo3 PanicException derives from BaseException
        if isinstance(exc, _NOT_PANICS) or type(exc).__name__ != "PanicException":
            raise
        if not _warned_panic:
            logger.warning("vidyut sandhi panicked on %r (%s); using the rules sandhi backend",
                           padas, exc)
            _warned_panic = True
        return None


def rejoin(padas: list[str], *, backend: str = "rules") -> list[Rejoin]:
    """Join adjacent SLP1 padas; return every licensed surface.

    ``backend="vidyut"`` uses vidyut's Pāṇinian joiner, and falls back to the rule
    table when the installed vidyut lacks it, a pada is not SLP1,
    or vidyut panics. With the default ``"rules"``, each rule row matching a junction
    (suffix of the left pada, prefix of the right) gives its own result. A junction
    with no row joins verbatim, marked ``rule=None``. Partial joins are deduped and
    capped at ``MAX_SURFACES``.
    """
    if backend not in BACKENDS:
        raise ValueError(f"unknown sandhi backend {backend!r}; expected one of {BACKENDS}")
    padas = [p for p in padas if p]
    if not padas:
        return []
    if backend == "vidyut" and _has_derive_vakyas():
        joined = _vidyut_rejoin_safe(padas)
        if joined is not None:
            return joined
    # state: (surface so far, junctions, letters of padas[i] already consumed on the left)
    states: list[tuple[str, tuple[Junction, ...], int]] = [("", (), 0)]
    for i in range(len(padas) - 1):
        left, right = padas[i], padas[i + 1]
        nxt: dict[tuple[str, int], tuple[Junction, ...]] = {}
        for prefix, js, cut_r in states:
            room = len(left) - cut_r
            opts = list(_options(left, right, room, len(right)))
            for norm, cut_l, text, cut_next, j in opts:
                key = (prefix + norm[cut_r:len(norm) - cut_l] + text, cut_next)
                nxt.setdefault(key, js + (j,))
            if not opts:
                key = (prefix + left[cut_r:], 0)
                nxt.setdefault(key, js + (Junction(left, right, left + right, None, None),))
        states = [(k[0], js, k[1]) for k, js in list(nxt.items())[:MAX_SURFACES]]
    out: dict[str, Rejoin] = {}
    for prefix, js, cut_r in states:
        surface = prefix + padas[-1][cut_r:]
        out.setdefault(surface, Rejoin(surface, js))
    return list(out.values())


def _fold(s: str) -> str:
    """Drop spaces, avagraha and punctuation, and the final visarga (or its s/r source)."""
    return re.sub(r"[^A-Za-z]", "", s).rstrip("Hsr")


def split_is_licensed(text_slp1: str, padas: list[str], *, backend: str = "rules") -> Licence:
    """True when some ``rejoin(padas)`` surface equals the input after folding.

    Folding removes spaces, avagraha and the final visarga on both sides.
    ``unruled`` lists the junctions that joined verbatim (no rule row) in the
    matching join, or in the first join when none matches.
    """
    target = _fold(text_slp1)
    joins = rejoin(padas, backend=backend)
    for r in joins:
        if _fold(r.surface) == target:
            return Licence(True, r, tuple(j for j in r.junctions if j.rule is None))
    unruled = tuple(j for j in joins[0].junctions if j.rule is None) if joins else ()
    return Licence(False, None, unruled)
