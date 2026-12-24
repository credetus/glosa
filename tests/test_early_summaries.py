"""Summaries that start while the outline is still being refined."""

from __future__ import annotations

import copy
import random
import re
import threading
import time

import pytest

from glosa import optimize as O
from glosa import summarize as SUM
from glosa.errors import LLMError
from glosa.tree import iter_nodes

WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa".split()


def _document(rng: random.Random) -> tuple[list[dict], list[str]]:
    """A random outline over random pages, whose pages print more headings than it has."""
    pages, printed = [], []
    for n in range(1, rng.randint(12, 70)):
        lines = []
        for _ in range(rng.randint(0, 3)):
            title = f"{rng.choice(WORDS)} {rng.choice(WORDS)} {len(printed)}".title()
            printed.append((title, n))
            lines += [
                title,
                *(" ".join(rng.choices(WORDS, k=12)) for _ in range(rng.randint(1, 30))),
            ]
        if rng.random() < 0.7:
            lines.insert(0, "the end of the text from the page before " * rng.randint(1, 20))
        pages.append("\n".join(lines))

    def level(items: list[tuple[str, int]], end: int, depth: int) -> list[dict]:
        nodes = []
        cuts = sorted(rng.sample(range(len(items)), min(len(items), rng.randint(1, 6))))
        for cut, following in zip(cuts, [*cuts[1:], None]):
            title, start = items[cut]
            stop = items[following][1] if following is not None else end
            node = {"title": title, "start_index": start, "end_index": max(start, stop)}
            inner = items[cut + 1 : following]
            if inner and depth < 4 and rng.random() < 0.5:
                node["nodes"] = level(inner, node["end_index"], depth + 1)
            nodes.append(node)
        return nodes

    return level(printed or [("Only", 1)], len(pages), 1), pages


class Model:
    """Lists the headings printed on the pages it is asked about, and "summarizes" with a
    digest of the prompt, so any difference in a prompt shows in the tree."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self.rng = rng
        self.prompts: list[str] = []
        self.busy = self.most = 0
        self.lock = threading.Lock()

    def complete_text(self, prompt, *, model, usage=None, reasoning_effort=None):
        with self.lock:
            self.prompts.append(prompt)
            self.busy += 1
            self.most = max(self.most, self.busy)
            pause = self.rng.random() * 0.003 if self.rng else 0
        time.sleep(pause)
        with self.lock:
            self.busy -= 1
        return self.reply(prompt)

    def reply(self, prompt: str) -> str:
        if "over-long section" in prompt:
            found = []
            for page, body in re.findall(r"<page_(\d+)>\n(.*?)\n</page_\d+>", prompt, re.DOTALL):
                titles = re.findall(r"^(?:[A-Z]\w+ ){2}\d+$", body, re.MULTILINE)
                found += [f'{{"title": "{t}", "page": {page}}}' for t in titles]
            return '{"subsections": [' + ", ".join(found) + "]}"
        digest = f"{len(prompt)}-{sum(map(ord, prompt))}"
        title = f', "title": "Named {digest}"' if "<headings>" in prompt else ""
        return f'{{"summary": "S {digest}"{title}}}'


@pytest.mark.parametrize("seed", range(40))
def test_same_tree_and_prompts_as_one_pass_after_the_other(seed):
    tree, pages = _document(random.Random(seed))
    plain = [p.replace("the end", "The End") for p in pages]  # another text of the same pages
    kw = {"model": "m", "usage": None, "concurrency": 5}

    first, apart = copy.deepcopy(tree), Model()
    O.optimize_tree(first, pages, mode="full", llm=apart, **kw)
    outline = copy.deepcopy(first)
    SUM.summarize_tree(first, plain, llm=apart, **kw)

    second, together = copy.deepcopy(tree), Model(random.Random(seed))
    stats: dict = {}
    with SUM.Summaries(second, plain, llm=together, **kw) as summaries:
        O.optimize_tree(
            second, pages, mode="full", llm=together, model="m", usage=None,
            stats=stats, summaries=summaries,
        )  # fmt: skip
        summaries.finish()
    assert second == first
    assert sorted(together.prompts) == sorted(apart.prompts)
    assert together.most <= 5
    assert [n["node_id"] for n in iter_nodes(second)] == [n["node_id"] for n in iter_nodes(outline)]


def _two_sections() -> tuple[list[dict], list[str]]:
    pages = [f"Alpha Beta {n}\n" + "words of a page " * 100 for n in range(1, 21)]
    tree = [
        {"title": "Short", "start_index": 1, "end_index": 4},
        {"title": "Long", "start_index": 5, "end_index": 20},
    ]
    return tree, pages


def _run(tree, pages, model, concurrency):
    with SUM.Summaries(tree, pages, llm=model, model="m", usage=None, concurrency=concurrency) as s:
        O.optimize_tree(tree, pages, mode="full", llm=model, model="m", usage=None, summaries=s)
        s.finish()
    return tree


def test_a_settled_section_is_summarized_while_the_outline_waits():
    summarized = threading.Event()

    class Waiting(Model):
        def reply(self, prompt):
            if "over-long section" in prompt:
                assert summarized.wait(20), "no summary started before the outline was done"
            else:
                summarized.set()
            return super().reply(prompt)

    tree = _run(*_two_sections(), Waiting(), 2)
    assert len(tree[1]["nodes"]) > 1 and all(n["summary"] for n in iter_nodes(tree))


def test_outline_calls_go_first():
    model = Model()
    _run(*_two_sections(), model, 1)
    kinds = ["over-long section" in p for p in model.prompts]
    assert kinds[0] and not kinds[-1] and model.most == 1


@pytest.mark.parametrize("concurrency", [1, 4, 16])
def test_a_refused_key_costs_one_round_of_calls(concurrency):
    """Not one call for each of the short sections, which could be summarized at once."""

    class Refusing(Model):
        def reply(self, prompt):
            raise LLMError("no key", status_code=401)

    pages = [f"Alpha Beta {n}\n" + "words of a page " * 100 for n in range(1, 61)]
    tree = [{"title": f"Short {n}", "start_index": n, "end_index": n} for n in range(1, 41)]
    tree.append({"title": "Long", "start_index": 41, "end_index": 60})
    model = Refusing()
    with pytest.raises(LLMError, match="no key"):
        _run(tree, pages, model, concurrency)
    assert any("over-long section" in p for p in model.prompts)
    assert len(model.prompts) <= concurrency


@pytest.mark.parametrize("broken", ["over-long section", "text chunk"])
def test_a_fatal_error_in_either_pass_ends_both(broken):
    class Failing(Model):
        def reply(self, prompt):
            if broken in prompt:
                raise LLMError("no key", status_code=401)
            return super().reply(prompt)

    tree, pages = _two_sections()
    model = Failing()
    with pytest.raises(LLMError, match="no key"):
        _run(tree, pages, model, 2)
    assert not [t for t in threading.enumerate() if t.name.startswith("glosa-summary")]
    asked = len(model.prompts)
    time.sleep(0.05)
    assert len(model.prompts) == asked <= 3


def test_merge_and_off_modes_summarize_too():
    for mode in ("merge", "off"):
        tree, pages = _two_sections()
        model = Model()
        with SUM.Summaries(tree, pages, llm=model, model="m", usage=None) as s:
            O.optimize_tree(tree, pages, mode=mode, llm=model, model="m", usage=None, summaries=s)
            s.finish()
        assert [n["summary"][:2] for n in tree] == ["S ", "S "]
