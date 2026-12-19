"""Compact keyword tables (PhraseSet) against the node trie they replace.

Every prefix-only keyword table used to be an Aho-Corasick node trie; it is now
a ``PhraseSet`` (normalized token tuples plus a prefix-hash early exit). These
tests build both over the real data lists and check that ``trie_prefix_match``,
``trie_full_match``, ``strip_trie_match`` and ``trie_matches_all`` agree on
phrase-derived and random token runs, in both directions and both case modes.
"""

from __future__ import annotations

import hashlib
import random
import unicodedata

import pytest

from glosa.flash import data
from glosa.flash._lazy import LazyTable, dict_phrases, dict_trie
from glosa.flash.labels.caption_text import trie_matches_all
from glosa.flash.model import _strip_diacritics, char_category
from glosa.flash.tokens.token_types import Token, wrap_tokens
from glosa.flash.tokens.tries import (
    BuiltTrie,
    PhraseSet,
    TrieConfig,
    _de_norm,
    build_trie,
    phrase_tokens,
    set_case_fold,
    set_reverse,
    strip_trie_match,
    trie_full_match,
    trie_prefix_match,
)

_TYPE_BY_CATEGORY = {1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6}


def _tok(text: str) -> Token:
    return Token(_TYPE_BY_CATEGORY.get(char_category(text[-1]), 7), text, [], True, char_category(text[0]), char_category(text[-1]))


def _view(parts: list[str]):
    return wrap_tokens([_tok(p) for p in parts])


def _trie(phrases: list[str], case_fold: bool, reverse: bool) -> BuiltTrie:
    cfg = set_case_fold(TrieConfig(), case_fold)
    if reverse:
        cfg = set_reverse(cfg)
    return build_trie(phrases, cfg)


def _shape(view):
    return None if view is None else (view.start, view.end, view.dir, view.length)


def _variants(rng: random.Random, phrases: list[str], vocab: list[str], n_random: int) -> list[list[str]]:
    """Token runs: each phrase, its prefixes, extensions, case and accent variants, splices and noise."""
    runs: list[list[str]] = []
    for phrase in phrases:
        parts = phrase_tokens(phrase)
        if not parts:
            continue
        runs.append(parts)
        runs.append(parts + [rng.choice(vocab)])
        runs.append(parts[:-1] + [rng.choice(vocab)])
        runs.append([p.upper() for p in parts] + [rng.choice(vocab), rng.choice(vocab)])
        runs.append([p.title() for p in parts])
        if len(parts) > 1:
            runs.append(parts[: rng.randrange(1, len(parts))])
        accented = [unicodedata.normalize("NFD", p).replace("e", "e\u0301", 1) for p in parts]
        runs.append(accented)
        other = phrase_tokens(rng.choice(phrases))
        runs.append(parts + other)
    for _ in range(n_random):
        runs.append([rng.choice(vocab) for _ in range(rng.randrange(1, 12))])
    return runs


_MAX_SOURCES = 1200


def _check_table(phrases: list[str], case_fold: bool, reverse: bool, seed: int, n_random: int = 300) -> int:
    """Both structures hold every phrase; the probe runs come from at most _MAX_SOURCES of them (seeded sample)."""
    rng = random.Random(seed)
    trie = _trie(phrases, case_fold, reverse)
    table = PhraseSet(phrases, case_fold, reverse)
    vocab = sorted({tok for p in phrases for tok in phrase_tokens(p)}) + ["the", "of", "1", ".", ":", "İ", "K", "Σ", "ǅ", "ﬁ"]
    sources = phrases if len(phrases) <= _MAX_SOURCES else rng.sample(phrases, _MAX_SOURCES)
    checked = 0
    for parts in _variants(rng, sources, vocab, n_random):
        view = _view(parts)
        for candidate in (view, view.slice(1), view.reverse(), view.slice(0, -1)):
            expect = trie_prefix_match(trie, candidate)
            got = trie_prefix_match(table, candidate)
            assert _shape(got) == _shape(expect), (parts, case_fold, reverse)
            assert trie_full_match(table, candidate) == trie_full_match(trie, candidate)
            assert _shape(strip_trie_match(candidate, table)) == _shape(strip_trie_match(candidate, trie))
            assert trie_matches_all(table, candidate) == trie_matches_all(trie, candidate)
            checked += 1
        # list input (not a view) is accepted too
        assert _shape(trie_prefix_match(table, [_tok(p) for p in parts])) == _shape(trie_prefix_match(trie, [_tok(p) for p in parts]))
    return checked


_DICTIONARY_KEYS = sorted(data.dictionaries())


@pytest.mark.parametrize("key", _DICTIONARY_KEYS)
def test_dictionary_tables_match_trie(key: str) -> None:
    phrases = data.dictionary(key)
    assert phrases
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    assert _check_table(phrases, True, False, seed) > 0
    if len(phrases) < 1000:
        assert _check_table(phrases, False, False, seed + 1, 100) > 0
        assert _check_table(phrases, True, True, seed + 2, 100) > 0


def test_boilerplate_table_matches_trie() -> None:
    phrases = data.read_json("boilerplate_phrases.json")
    assert len(phrases) > 5000
    assert _check_table(phrases, True, False, 7, n_random=1000) > 10000


def test_combined_section_heading_is_any_of_three() -> None:
    """The reference's union trie over section/abstract/references equals any() over the three tables."""
    keys = ("section_keywords", "abstract_keywords", "references")
    lists = [data.dictionary(k) for k in keys]
    union = _trie([p for lst in lists for p in lst], True, False)
    tables = [PhraseSet(lst) for lst in lists]
    rng = random.Random(3)
    vocab = sorted({tok for lst in lists for p in lst for tok in phrase_tokens(p)})
    runs = _variants(rng, [p for lst in lists for p in lst[::7]], vocab, 2000)
    for parts in runs:
        view = _view(parts)
        for candidate in (view, view.slice(0, -1)):
            assert trie_matches_all(union, candidate) == any(trie_matches_all(t, candidate) for t in tables)


def test_inline_and_edge_tables() -> None:
    cases = {
        "reference": ["lists the", "presents", "show the", "showed the", "shows"],
        "empty-phrases": ["", "   ", "a b", "a"],
        "punct": ["vol.", "etc.", "et al.", "no.", "§", "1.2"],
        "equation": ["equation", "equation.", "eqn", "eq", "phương trình", "εξίσωση", "方程", "방정식"],
    }
    for i, phrases in enumerate(cases.values()):
        for case_fold in (True, False):
            for reverse in (False, True):
                _check_table(phrases, case_fold, reverse, 100 + i, n_random=200)


def test_empty_table_and_empty_tokens() -> None:
    table = PhraseSet([])
    assert table.max_len == 0 and len(table) == 0
    assert trie_prefix_match(table, _view(["a"])) is None
    assert trie_prefix_match(PhraseSet(["a"]), _view([])) is None
    assert not trie_full_match(PhraseSet(["a"]), _view([]))


def test_prefix_hash_early_exit_is_only_an_optimization() -> None:
    """With every prefix hash forced present (worst-case collisions) results are unchanged."""

    class _Colliding(PhraseSet):
        __slots__ = ()

        def _extends(self, chained: int) -> bool:
            return True

    phrases = data.dictionary("section_keywords")
    exact = PhraseSet(phrases)
    loose = _Colliding(phrases)
    rng = random.Random(11)
    vocab = sorted({tok for p in phrases for tok in phrase_tokens(p)})
    for parts in _variants(rng, phrases[::5], vocab, 500):
        view = _view(parts)
        assert _shape(trie_prefix_match(loose, view)) == _shape(trie_prefix_match(exact, view))


def test_de_norm_fast_path_matches_full_normalization() -> None:
    rng = random.Random(5)
    alphabet = "aZé\u0301\u0308İıKΣσςǅﬁß.-1 \u00a0Åå\u212b\u1e9e"
    samples = ["", "ABC", "Ab.c", "İstanbul", "ΣΑΣ", "K", "\u212b", "Straße"]
    samples += ["".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 8))) for _ in range(3000)]
    samples += ["".join(chr(rng.randrange(32, 127)) for _ in range(rng.randrange(1, 10))) for _ in range(3000)]
    for text in samples:
        for case_fold in (True, False):
            assert _de_norm(text, case_fold) == _strip_diacritics(text.lower() if case_fold else text)


def test_shared_tables_and_kinds() -> None:
    assert dict_phrases("section_keywords") is dict_phrases("section_keywords")
    assert dict_trie("volume_words") is dict_trie("volume_words")
    assert dict_phrases("volume_words") is not dict_trie("volume_words")
    from glosa.flash.blocks.join_rules import SECTION_HEADING_TABLES
    from glosa.flash.classification.keyword_tables import (
        BOILERPLATE_TRIE,
        COPYRIGHT_TRIE,
        VOLUME_WORDS_TRIE,
    )
    from glosa.flash.classification.toc_boilerplate import INSTITUTION_THESIS_TRIE
    from glosa.flash.heading_detection.keyword_tables import (
        ABSTRACT_KEYWORDS_TRIE,
        REFERENCES_TRIE,
        SECTION_KEYWORDS_TRIE,
    )

    assert SECTION_HEADING_TABLES == (SECTION_KEYWORDS_TRIE, ABSTRACT_KEYWORDS_TRIE, REFERENCES_TRIE)
    for table in (COPYRIGHT_TRIE, VOLUME_WORDS_TRIE, INSTITUTION_THESIS_TRIE):
        assert isinstance(table, LazyTable) and isinstance(table.get(), BuiltTrie)
    assert isinstance(SECTION_KEYWORDS_TRIE.get(), PhraseSet)
    assert isinstance(BOILERPLATE_TRIE.get(), PhraseSet)


def test_aho_corasick_refuses_phrase_set() -> None:
    from glosa.flash.tokens.tries import aho_corasick_tokens

    with pytest.raises(TypeError):
        aho_corasick_tokens(PhraseSet(["a"]), _view(["a"]))


def test_script_bucket_blob() -> None:
    """The blob is the reference engine's script_bucket_table.json (a list of 4096
    small ints) written as bytes; the digest was taken when it was converted."""
    blob = data.script_buckets()
    assert isinstance(blob, bytes) and len(blob) == 4096
    assert data.script_buckets() is blob
    assert set(blob) <= set(range(1, 11))
    assert hashlib.sha256(blob).hexdigest() == "d9ade8bebcc008f8b8a010fc9c03c54ee069e0fa917dd02d475a5c36cd9fd470"
