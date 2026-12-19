"""Deterministic corpora shared by the tree, optimize and summarize tests.

The generators below are the ones used to cross-check glosa against the
reference implementation (pageindex 0.8.13): the ``*_DIGESTS`` constants are
per-case digests of the reference's outputs on these exact inputs, so a test
that recomputes them with glosa proves the port still matches case by case.
The generators use only ``random.Random(seed)`` methods whose sequences are
stable across Python versions.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import random
import re

from glosa import tree as T

# --------------------------------------------------------------------------- generators

WORDS = [
    "Introduction",
    "Methods",
    "Results",
    "Discussion",
    "Background",
    "Overview",
    "Data",
    "Model",
    "Training",
    "Evaluation",
    "Appendix",
    "Scope",
    "Risk",
    "Revenue",
    "Notes",
    "Chapter",
    "Summary",
    "Tables",
    "Analysis",
    "Design",
]
ODD = [
    "",
    "1",
    "2.3",
    "3 Results",
    "IV. Scope",
    "第一章 概要",
    "データ 分析",
    "Résumé",
    "ﬁnance",
    "Straße",
    "2019 年度",
    "A/B tests",
    "  spaced   out  ",
    "Q&A",
    "Ⅳ Roman",
    "١٢ عربى",
    "x" * 210,
]


def rand_title(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.12:
        return rng.choice(ODD)
    n = rng.randint(1, 3)
    title = " ".join(rng.choice(WORDS) for _ in range(n))
    if rng.random() < 0.3:
        title = f"{rng.randint(1, 9)} {title}"
    if rng.random() < 0.1:
        title = f"{rng.randint(1, 9)}.{rng.randint(1, 9)} {title}"
    return title


def rand_tree(rng: random.Random, n_pages: int, max_depth: int = 3) -> list[dict]:
    def build(lo: int, hi: int, depth: int, parent_title: str | None) -> list[dict]:
        span = hi - lo + 1
        k = min(rng.randint(1, 4), span)
        starts = sorted(rng.sample(range(lo, hi + 1), k))
        nodes: list[dict] = []
        for i, s in enumerate(starts):
            if i + 1 < len(starts):
                e = max(s, starts[i + 1] - rng.choice([0, 1]))
            else:
                e = hi
            node = {"title": rand_title(rng), "start_index": s, "end_index": e}
            if depth < max_depth and e - s >= 1 and rng.random() < 0.55:
                child_lo = min(e, s + rng.choice([0, 0, 1, 2]))
                kids = build(child_lo, e, depth + 1, node["title"])
                if rng.random() < 0.25 and kids and kids[0]["start_index"] > s:
                    kids.insert(
                        0,
                        {
                            "title": node["title"] + " (intro)",
                            "start_index": s,
                            "end_index": kids[0]["start_index"],
                        },
                    )
                node["nodes"] = kids
                if rng.random() < 0.15:
                    node["end_index"] = kids[0]["start_index"]  # legacy: end stops at first child
            nodes.append(node)
            if rng.random() < 0.15:  # a same-span sibling
                twin = {"title": rand_title(rng), "start_index": s, "end_index": node["end_index"]}
                if "nodes" not in node:
                    nodes.append(twin)
            if rng.random() < 0.05:
                node["key_items"] = [rand_title(rng)]
        return nodes

    return build(1, n_pages, 1, None)


def rand_lines(rng: random.Random, tree: list[dict], n_pages: int) -> list[list[str]]:
    """Per-page lines: headings of nodes starting on a page, at the top or mid-page."""
    pages: list[list[str]] = [[] for _ in range(n_pages)]
    header = "Running Header" if rng.random() < 0.3 else None
    stack = list(tree)
    starts: dict[int, list[str]] = {}
    while stack:
        n = stack.pop()
        starts.setdefault(n["start_index"], []).append(n["title"])
        stack.extend(n.get("nodes") or [])
    for p in range(1, n_pages + 1):
        lines: list[str] = []
        if header and rng.random() < 0.7:
            lines.append(header)
        body = [f"body text {p}.{i} lorem ipsum" for i in range(rng.randint(0, 4))]
        heads = starts.get(p, [])
        for h in heads:
            if rng.random() < 0.85:
                pos = 0 if rng.random() < 0.5 else rng.randint(0, len(body))
                body.insert(pos, h if rng.random() < 0.8 else f"{rng.randint(1, 9)} {h}")
        lines.extend(body)
        if header and rng.random() < 0.2:
            lines.append(header)
        if rng.random() < 0.1:
            lines = []
        pages[p - 1] = [ln.strip() for ln in lines if ln.strip()]
    return pages


def page_texts_from_lines(lines: list[list[str]]) -> list[str]:
    return ["\n".join(ls) + ("\n" if ls else "") for ls in lines]


STRINGS = [
    "",
    " ",
    "Introduction",
    "1 Introduction",
    "1.2 Introduction",
    "1. Introduction",
    "INTRODUCTION",
    "Intro-duction",
    "第一章 概要",
    "第一章概要",
    "2019 年度 報告",
    "2019年度報告",
    "データ 分析",
    "ﬁnance",
    "finance",
    "Straße",
    "STRASSE",
    "İstanbul",
    "istanbul",
    "Ⅳ",
    "IV",
    "١٢ عربى",
    "１２ Results",
    "12 Results",
    "Results",
    "e\u0301cole",
    "école",
    "  a  b  ",
    "A/B",
    "a b",
    "3",
    "3 3 Data",
    "Data",
    "Q&A",
    "Q A",
    "x\u3000y",
    "x\u00a0y",
    "中 文",
    "中文",
    "abc 中",
    "abc中",
    "\u0661 2 Data",
    "Ⅳ. Scope",
    "Scope",
    "—",
    "...",
    "_under_score",
    "under score",
]


def string_pairs() -> list[tuple[str, str]]:
    rng = random.Random(7)
    pairs = [(a, b) for a in STRINGS for b in STRINGS if rng.random() < 0.08]
    pairs += [
        ("1 Introduction", "Introduction"),
        ("Introduction", "2 Introduction"),
        ("1 Introduction", "2 Introduction"),
        ("3", "3"),
        ("3 Data", "Data"),
        ("第一章 概要", "第一章概要"),
        ("2019 年度", "2019年度"),
        ("１２ Results", "Results"),
    ]
    return pairs


def heading_cases() -> list[dict]:
    rng = random.Random(11)
    cases = []
    for _ in range(300):
        title = rand_title(rng)
        page = []
        for _ in range(rng.randint(0, 4)):
            r = rng.random()
            if r < 0.3:
                page.append(title)
            elif r < 0.4:
                page.append(f"{rng.randint(1, 9)} {title}")
            elif r < 0.5:
                page.append(title + " continued here")
            else:
                page.append(rand_title(rng))
        cases.append(
            {"lines": [page], "heading": rng.choice([title, title.lower(), rand_title(rng)])}
        )
    return cases


def tree_cases(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        n_pages = rng.randint(1, 40)
        tree = rand_tree(rng, n_pages, max_depth=rng.randint(1, 4))
        lines = rand_lines(rng, tree, n_pages)
        out.append({"n_pages": n_pages, "tree": tree, "lines": lines})
    return out


# ----------------------------------------------------------------- expand docs


def expand_cases(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        n_pages = rng.randint(8, 45)
        lines: list[list[str]] = []
        heading_no = 0
        size = rng.choice([4, 12, 30, 60])
        for p in range(1, n_pages + 1):
            page = ["Report page header"] if rng.random() < 0.3 else []
            body = [
                f"paragraph {p}.{i} " + "words " * rng.randint(5, 14)
                for i in range(rng.randint(1, size))
            ]
            for _ in range(rng.choice([0, 0, 1, 1, 2])):
                heading_no += 1
                level = "H" if rng.random() < 0.3 else "S"
                h = f"{level} {rng.choice(WORDS)} {heading_no}"
                pos = 0 if rng.random() < 0.6 else rng.randint(0, len(body))
                body.insert(pos, h)
            page.extend(body)
            lines.append(page)
        # top-level: a few big frontier nodes, some with children
        k = rng.randint(1, 3)
        starts = sorted(rng.sample(range(1, n_pages + 1), k))
        if starts[0] != 1 and rng.random() < 0.5:
            starts[0] = 1
        tree = []
        for i, s in enumerate(starts):
            e = starts[i + 1] if i + 1 < len(starts) else n_pages
            if i + 1 < len(starts) and rng.random() < 0.5:
                e = max(s, starts[i + 1] - 1)
            title = rng.choice([f"Part {i + 1}", rand_title(rng)])
            node = {"title": title, "start_index": s, "end_index": e}
            if rng.random() < 0.3 and e - s > 8:
                mid = rng.randint(s + 1, e - 1)
                node["nodes"] = [
                    {"title": f"Sub {i}", "start_index": s, "end_index": mid},
                    {"title": f"Sub {i}b", "start_index": mid, "end_index": e},
                ]
            tree.append(node)
            # make sure top-level titles are printed at their start page sometimes
            if rng.random() < 0.6:
                lines[s - 1].insert(0, title)
        out.append(
            {
                "n_pages": n_pages,
                "tree": tree,
                "lines": lines,
                "pages": page_texts_from_lines(lines),
                "noise": rng.randint(0, 3),
            }
        )
    return out


_RANGE = re.compile(r"Pages: (\d+)-(\d+)")


def fake_expand_answer(prompt: str, pages: list[str], noise: int, title: str) -> dict:
    title = " ".join(title.split())  # the prompt carries the title whitespace-collapsed
    m = _RANGE.search(prompt)
    start, end = int(m.group(1)), int(m.group(2))
    subs = []
    for p in range(start, end + 1):
        for ln in pages[p - 1].splitlines():
            ln = ln.strip()
            if ln.startswith("H " if end - start + 1 > 12 else "S "):
                subs.append({"title": ln, "page": p})
    h = int(hashlib.sha1(f"{title}|{start}|{end}".encode()).hexdigest(), 16)
    if noise >= 1:
        subs.append({"title": "Invented Heading", "page": start})
        subs.append({"title": "H out of range", "page": end + 5})
    if noise >= 2 and subs:
        subs.insert(0, dict(subs[-1]))  # a duplicate / out of order
        subs.append({"title": title, "page": start})  # own title
    if noise >= 3:
        subs = list(reversed(subs)) if h % 2 else subs
    if h % 7 == 0:
        subs = []
    return {"subsections": subs}


# ----------------------------------------------------------------- summaries


def summary_cases(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        n_pages = rng.randint(1, 25)
        tree = rand_tree(rng, n_pages, max_depth=rng.randint(1, 3))
        lines = rand_lines(rng, tree, n_pages)
        # pad some pages so leaves cross the small-leaf threshold
        for ls in lines:
            if rng.random() < 0.5:
                ls.extend(
                    [
                        f"filler sentence about the topic number {i} with more words"
                        for i in range(rng.randint(5, 30))
                    ]
                )
        # same-page flags as optimize would leave them
        stack = list(tree)
        while stack:
            n = stack.pop()
            if not n.get("nodes") and rng.random() < 0.1:
                n["_same_page"] = True
                n["key_items"] = [n["title"], rand_title(rng)]
            stack.extend(n.get("nodes") or [])
        out.append({"tree": tree, "pages": page_texts_from_lines(lines)})
    return out


def digest(text: str, n: int = 10) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def fake_summary_reply(kind: str, payload: str, wants_title: bool) -> str | None:
    """None means: fail this call."""
    d = digest(payload)
    if d[0] == "0":
        return ""
    if d[0] == "1":
        return None
    obj = {"summary": f"{kind}:{d}"}
    if wants_title:
        obj = {"title": f"T {d[:6]}", **obj}
    return json.dumps(obj)


# model replies the summary parsers are checked on (see test_summarize.py)
REPLIES = [
    '{"summary": "a"}',
    '```json\n{"summary": "b",}\n```',
    "plain text",
    "",
    "   ",
    '{"title": "T  x", "summary": ["p", " q "]}',
    '{"summary": null}',
    '{"summary": 5}',
    'Sure! {"summary": "c"} done',
    '{"summary": "None of the above"}',
    '{"title": 7, "summary": "s"}',
    '{"title": ["a", "b"], "summary": "s"}',
    "{bad json",
    '{"summary": "x\ny"}',
    '{"summary": "trailing",}',
    "{'summary': 'single'}",
    '{"other": 1}',
    "[1, 2]",
]


def deep(x):
    return copy.deepcopy(x)


def record_digest(obj) -> str:
    """The digest the reference digests were computed with."""
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def mismatches(got: list[str], want: list[str]) -> list[int]:
    assert len(got) == len(want)
    return [i for i, (a, b) in enumerate(zip(got, want)) if a != b]


# --------------------------------------------------------------------------- reference digests

N_TREE_CASES = 120
N_EXPAND_CASES = 60
N_SUMMARY_CASES = 80

TREE_DIGESTS = (
    "33dd826d3a c39e15ccb7 e461da9b38 a17a5d0016 c2bc4ca16b fd354bf2b4 b0214274c2 7e8bec3fd4 "
    "d871076b6d c150161f24 e26ccd133c 9474aa6664 a69b1e21be 31c190b710 215fdeee07 9fd053f1e4 "
    "13a125a21b b5ac2863c2 e8f43a8af1 97d0cd720b fefc5a27ec 1ef0750f51 1f8c1cae26 82860efca4 "
    "6558c7a19c be188153e8 a51e78ca83 a37d21bc96 eb29f1a499 64f4dd83a9 be62761446 ba2e3569fb "
    "b39b14c086 784af6ddc8 9982f2ed10 5cb5c0ef94 c5973ea784 660f211a1b 9ebff08f12 ccbd485c07 "
    "118d101129 894a66c8e3 2e74f3603a 887f3d8825 55c77f1a4a 882ba61e27 9e9459ad1c cd468cea85 "
    "60f6d68611 946847a9a5 7a4588857b 5e51fce55e 1696656f96 55713fb22b 3c3bb0d9ff 33edf656b7 "
    "d15478d636 9f3a8ebdb9 da3c67e521 09c722890e e568a4f95b 62128826fa 754647d5ab ad75b42862 "
    "68ff0cdd92 66e43bf8a4 d70a5f7d84 2c213323a6 c0c4302a53 80b350d7f5 b835530b41 97aa95f337 "
    "5b867c209b 6062321dfe c11d3fcd17 7c94ae7bd2 f332a64941 c89354efce c7b7e404ab fbd162c2f3 "
    "e55e5b779e fdcf441182 7a475b99b6 ff799f6fa5 822586f72e 0179082dd2 c9b9c54f01 50f521a149 "
    "fca228afb8 e5c9082bbf df3ed5a18f b7dd85eb4b 0dcaccc730 bae0934d63 2195ea4589 03d1bf5018 "
    "1cb4191513 d26c11b1ee bf01d9976a 6f84a1eb4b 01ae598d71 c086c6db61 1d20f4950e 6c0f4c5a21 "
    "4c5eeca7ba ff171743f4 b084c9f1c2 83bdfd4a99 5aead9dbeb ccb1bc64cf a5d96b3b67 1eb401c7b1 "
    "1a4b773c7a 248d5cf858 a2f589acd1 d70022599f ffc06a70bf bc87b214fd b8f4b6d8e6 21d630d36b"
).split()

OPTIMIZE_DIGESTS = (
    "aa82030e9b 02b49fadee eaed0aa146 9f47d75325 99991bc357 56115e0f1c aeb30faaf3 2637956e4e "
    "b5062b36a7 c15600f975 cec995e56f 19e9e7232d 3c65f09648 9a65129464 b3c4f0792a aa62179288 "
    "a04a4b264c 694367eadb f446a61801 866e711fe5 0b382c93b1 d15c3ed27c 126dc3006e e82487cb38 "
    "131a0f6e94 71a2df373f 5e4fcb6b32 903323ed0c 8001c74faa e8736a6bd0 52ea3f5e22 059df8974d "
    "9297e1ed78 331770b0f8 1750afc4ba 60920e21b1 24a51a4abf 5836a26acb 303d451a8f 73355c2341 "
    "ec5941ca2b 17ef72e276 58df356f26 15e8f94984 3ea2f392bc 10139e11d3 9a208bc0d9 3967f8a4dc "
    "7190e32379 3c0caea125 2be3bad664 a04ee4c6f3 a36dcb8adf 3fe82d2657 dd62ddd747 f3b8417891 "
    "62b18478d9 e509e0ce78 7220f7064b 8264a1e783 b43f7d851a 5f95347a54 0069e5c966 2caf1ff776 "
    "b7915308ab 749ce9da73 16ff7a23c3 40afac5588 1032dd5b30 5a10c79ed0 166f41d1ef 578a1b50ac "
    "394fce2195 415fcbc55e 69531c5965 4ee56db3b9 bcb037453f 311bae7424 b5d8987bfc 3ab8e1c58a "
    "4fbca3ef6f 1f7327c344 6994863db8 3946635798 bfcdd65e4e ca1063c6cd e74ca10948 3ffcdaaefc "
    "2217b17641 cca6548af4 435ef3575f c11ca767cf e5289e6510 eeef3592b5 316444a61a 2143a04643 "
    "f66ef229ed 12681ce98c 08b0b61d55 dccec17e49 c9b1cd75f5 c952709bbb 55084809e5 7b87731f61 "
    "0f74c7095b 1ab3db2e80 2462e509d7 81b8314763 8559b84d06 9357cd7684 3a0fe092af 50caa86a21 "
    "f2e1bb8ff3 d7162c2cb2 76db84b1e8 34433d7239 bc4a0c8f9c cfb9829a8e 9ff6d3d4eb ea9d3280a1"
).split()

EXPAND_DIGESTS = (
    "f17cee48fe 93e53b99b1 5ff62787ab bc77fb50c8 799f514442 8fee149049 6854e8129c aba92fdfbe "
    "fec7b6c0c3 dd73b11a11 c98e8a036f 9bb9da7c76 c4c3efaee7 4142ae931e bdba0916ed 7a93b67286 "
    "da595116e3 30fddec57d eb6c60f65d 10d6806491 6c2e7919d5 6a7f9bae47 6b13259d7e 5603bcaa6b "
    "f02e329ee5 d5d281da36 7e86bad140 3d0bec30d6 b4d5ecae92 ab1a220d19 ea1d65e0d9 5222e194de "
    "8905f63c4d 3ab90539fe 624f9ef2e9 c56cd8df03 093094462b ec228a754e c00d7aecaf c99a81c4b0 "
    "d8ef42f49b 0beb2a2c44 3a7c492e4d 9624a7aaf0 2baf51da31 6643e22ea4 96af82bca6 380562815a "
    "f786a4a80b 8e17749279 5c1860a2f7 7352cf06cc 39b3352b59 9b490b9acc cf6a09e694 95b444717b "
    "05c8c726f6 e31224d7d8 388a68c817 5f293da601"
).split()

SUMMARY_DIGESTS = (
    "974bc70c30 a06ad056c6 c75140d7db 1e72f6756b a7a53e5bbb 4b0135c297 225a8c2110 3ae90218ce "
    "a3a6d6b1f4 dda3c9a168 a503dcd2ed 2498c7540e 16bfb1d05f 088fff83b0 0e87a42a7d 6b7e09a528 "
    "068a4d386f 52c268b5d8 136d88638e f7b33eba69 39f4af5d7c 75609cc633 328393f6b3 8d09946532 "
    "1d4f13c6b9 8f436b828f 67e9b59d60 8e2d5052e6 2e485abb63 0bb2801904 90e0e35320 e6e4574871 "
    "7158d179a8 265929e079 679c44d118 031c3cbee4 16bca3b47f df2a73f44e c6f4a3b5ae d0472d4bba "
    "35638ff7c1 83763142d9 520c7a4ffc b2af7c115b 946d2ea621 570df3461c 7e864ec23f a696e45308 "
    "431806a3a9 6a721ba0ab dcbe7c8c36 e042f6f5b3 4a6e3feeee 39d2a08343 2d3f4ae3f1 0a706a5185 "
    "30e6ca3761 e61b18a8a2 f1b2146ba9 430d784206 1624a59ea2 86e21c02c2 3ff1707dbe b68519b689 "
    "c627ccef10 f4a3e02489 aac130eb54 2382958454 15cf5e5382 c227de2614 6ccbacf26e a5303053ea "
    "10fad89b0e ff4a494bbf 7853bf5ddf 3093e972ec ad27d8c4e0 36b8de4499 b906e31868 b3f131094d"
).split()

NORMALIZE_DIGEST = "b3386241e3"
SAME_HEADING_DIGEST = "3c4dd4ab52"
HEADING_AT_PAGE_START_DIGEST = "652af10d6e"


# --------------------------------------------------------------------------- tree corpus


def tree_record(case: dict) -> dict:
    """What the reference recorded per tree case (tree-module functions)."""
    t = deep(case["tree"])
    record: dict = {"next_id": T.write_node_id(t), "ids": t}
    record["own_pages"] = [
        None if (span := T.own_pages(n)) is None else list(span) for n in T.iter_nodes(t)
    ]
    heads = T.outline_headings(t)
    record["outline"] = T.outline_text(heads)
    record["outline_flat"] = T.flat_outline_text(heads)
    buf = io.StringIO()
    T.print_tree(t, file=buf)
    record["print_tree"] = buf.getvalue()
    buf = io.StringIO()
    T.print_tree(t, exclude_fields=["key_items"], file=buf)
    record["print_tree_excl"] = buf.getvalue()
    record["remove_fields"] = T.remove_fields(t, ["node_id"], max_len=5)
    record["cover"] = T.cover_subtree_ranges(deep(case["tree"]))
    return record


def test_tree_corpus_matches_reference():
    cases = tree_cases(1, N_TREE_CASES)
    got = [record_digest(tree_record(case)) for case in cases]
    assert mismatches(got, TREE_DIGESTS) == []


def test_generators_are_stable():
    # the digests are only meaningful while the generated inputs stay the same
    assert record_digest(tree_cases(1, 3)) == record_digest(tree_cases(1, 3))
    assert tree_cases(1, 1)[0]["n_pages"] == tree_cases(1, 5)[0]["n_pages"]
