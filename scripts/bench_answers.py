"""Answer-quality benchmark: glosa against pageindex, with a real model.

The questions are in ``scripts/bench/questions.json`` (each with a checked answer
and the pages that hold it), the documents in ``scripts/bench/documents.json``.
The PDFs are not in the repository: download them from the addresses there into one
folder, named ``<doc>.pdf`` (the address of ``fontspec`` is an archive that holds it).

1. ``run`` indexes the documents with both tools and asks the questions::

       GLOSA_REF_PYTHON=<python with pageindex 0.8.13> \\
       uv run --env-file .env python scripts/bench_answers.py run --docs DIR --out DIR

   Both tools get the same models, the same turn limit and their own defaults
   otherwise. Every model call goes through a proxy on localhost, which holds the
   real key, counts the tokens of both tools alike, waits out rate limits and stops
   everything at ``--max-tokens``. Finished work is kept: run it again to go on.

2. ``pack`` writes the answers for graders who must not know which tool gave them:
   shuffled, under random keys, with citations in one neutral form.

3. ``score`` reads the graders' verdicts and prints the comparison.

4. ``texts`` compares the page texts that both tools stored: it needs no model, only
   the libraries that ``run`` made.

It reads ``OPENAI_BASE_URL``, ``OPENAI_API_KEY``, ``OPENAI_INDEX_MODEL`` and
``OPENAI_CHAT_MODEL`` and never prints or stores their values.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import queue
import random
import re
import sqlite3
import subprocess
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "scripts" / "bench"
TURNS = 10  # both tools' default, passed to both
PATIENCE = 420  # seconds the proxy goes on asking a server that is busy or failing
#: A 429 that says this is not over in a minute: an allowance is used up.
DAILY = re.compile(r"resets every \d*\s*(?:d|w|M|day|week|month)\b|per day|insufficient_quota")
#: Both tools' flash mode finds no structure in these; a user would then take standard mode.
STANDARD_ONLY = ("census-income-2022", "fomc-sep", "scotus-loper")
_GAPS = re.compile(r"[\s\-\u00ad\u2010\u2011\ufffe]+")
CITE = re.compile(r"<cite\b[^>]*?\bpage\s*=\s*[\"']([^\"']*)[\"'][^>]*?/?>(?:\s*</cite>)?", re.I)


# --------------------------------------------------------------------------- the proxy


class Upstream:
    """Forwards the tools' calls to the real server and keeps the books."""

    def __init__(self, out: Path, *, max_tokens: int, max_new_tokens: int, concurrency: int) -> None:
        import httpx

        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ["OPENAI_API_KEY"]
        self.out = out
        self.max_tokens = max_tokens
        self.slots = threading.Semaphore(concurrency)
        self.lock = threading.Lock()
        self.client = httpx.Client(timeout=httpx.Timeout(600.0, connect=20.0))
        self.log_path = out / "calls.jsonl"
        self.tokens = 0
        self.stopped = ""  # why no more calls are sent
        if self.log_path.exists():
            with self.log_path.open(encoding="utf-8") as lines:
                self.tokens = sum(json.loads(line)["total"] for line in lines)
        self.stop_at = self.tokens + max_new_tokens

    def _clean(self, text: str) -> str:
        host = self.base.split("://", 1)[-1].split("/", 1)[0]
        return text.replace(self.key, "[key]").replace(host, "[server]")

    def forward(self, tag: str, path: str, body: bytes) -> tuple[int, bytes]:
        import httpx

        if self.tokens >= min(self.max_tokens, self.stop_at):
            self.stopped = self.stopped or "the token limit of this run is reached"
        if self.stopped:
            return 402, json.dumps({"error": {"message": self.stopped}}).encode()
        headers = {"authorization": f"Bearer {self.key}", "content-type": "application/json"}
        started = time.monotonic()
        status, data, tries = 599, b"", 0
        with self.slots:
            while tries == 0 or (time.monotonic() - started < PATIENCE and not self.stopped):
                tries += 1
                wait = min(60.0, 2.0**tries) * random.uniform(0.5, 1.0)
                try:
                    reply = self.client.post(self.base + path, content=body, headers=headers)
                except httpx.HTTPError as exc:
                    status, data = 599, json.dumps({"error": {"message": type(exc).__name__}}).encode()
                else:
                    status, data = reply.status_code, reply.content
                    if status != 429 and status < 500:
                        break
                    if status == 429 and DAILY.search(reply.text):
                        self.stopped = "the server's token limit is used up: go on when it resets"
                        break
                    hint = reply.headers.get("retry-after", "")
                    if hint.replace(".", "", 1).isdigit():
                        wait = min(60.0, float(hint)) + random.random()
                time.sleep(wait)
        try:
            usage = json.loads(data).get("usage") or {}
        except (ValueError, AttributeError):
            usage = {}
        sent = usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
        made = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        row = {
            "tag": tag, "status": status, "tries": tries, "seconds": round(time.monotonic() - started, 2),
            "sent": sent, "cached": details.get("cached_tokens") or 0, "made": made, "total": sent + made,
        }  # fmt: skip
        with self.lock:
            self.tokens += sent + made
            with self.log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(row) + "\n")
        if status >= 400:
            data = self._clean(data.decode("utf-8", "replace")).encode()
        if "~ask~" in tag:  # the last call holds the whole conversation
            with gzip.open(self.out / "conversations" / f"{tag}.json.gz", "wt", encoding="utf-8") as kept:
                kept.write(self._clean(f'{{"request": {body.decode("utf-8", "replace")}, "reply": {data.decode("utf-8", "replace")}}}'))
        return status, data


def serve(upstream: Upstream) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            _, tag, _, rest = self.path.split("/", 3)  # /<tag>/v1/chat/completions
            if json.loads(body).get("stream"):
                status, data = 400, b'{"error": {"message": "the benchmark proxy does not stream"}}'
            else:
                status, data = upstream.forward(tag, "/" + rest, body)
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# --------------------------------------------------------------------------- the workers


def worker(tool: str) -> None:
    """One tool under its own interpreter: a task per line on stdin, a result per line on stdout."""
    import logging
    import warnings

    sys.stdin.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    answers, sys.stdout = sys.stdout, sys.stderr  # whatever a tool prints is not a result
    answers.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    index_model, chat_model = os.environ["BENCH_INDEX_MODEL"], os.environ["BENCH_CHAT_MODEL"]

    def client(task: dict[str, Any]) -> Any:
        if tool == "pageindex":
            from pageindex import PageIndexClient

            backend = {"api_base": task["url"], "api_key": "bench"}
            return PageIndexClient(
                index={"model": f"openai/{index_model}", "storage_path": task["library"], "backend": backend},
                chat={"model": f"openai/{chat_model}", "backend": backend},
            )
        from glosa import GlosaClient

        backend = {"base_url": task["url"], "api_key": "bench"}
        return GlosaClient(
            index={"model": index_model, "storage_path": task["library"], "backend": backend},
            chat={"model": chat_model, "backend": backend},
        )

    for line in sys.stdin:
        task = json.loads(line)
        started = time.monotonic()
        result: dict[str, Any] = {"tag": task["tag"]}
        try:
            if task["kind"] == "index":
                result["doc_id"] = client(task).submit_document(task["pdf"], mode=task["mode"])["doc_id"]
            else:
                citations = "page" if tool == "pageindex" else True
                result["answer"] = client(task).chat(
                    task["question"], doc_id=task["doc_id"], citations=citations, max_turns=TURNS
                )
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        result["seconds"] = round(time.monotonic() - started, 1)
        answers.write(json.dumps(result, ensure_ascii=False) + "\n")
        answers.flush()


class Pool:
    """``size`` worker processes of one tool; ``run`` gives each the next task when it is free."""

    def __init__(self, tool: str, source: str | None, size: int) -> None:
        keep = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI")}
        keep |= {
            "BENCH_INDEX_MODEL": os.environ["OPENAI_INDEX_MODEL"],
            "BENCH_CHAT_MODEL": os.environ.get("OPENAI_CHAT_MODEL") or os.environ["OPENAI_INDEX_MODEL"],
            "OPENAI_API_KEY": "bench",
            "OPENAI_AGENTS_DISABLE_TRACING": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        python = sys.executable
        if source is None:
            python = os.environ["GLOSA_REF_PYTHON"]
            keep.pop("PYTHONPATH", None)
        else:
            keep["PYTHONPATH"] = source
        command = [python, str(Path(__file__).resolve()), "worker", tool]
        self.processes = [
            subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                env=keep, encoding="utf-8",
            )
            for _ in range(size)
        ]  # fmt: skip

    def run(self, tasks: list[dict[str, Any]], done: Any, stopped: Any) -> None:
        todo: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        for task in tasks:
            todo.put(task)

        def feed(process: subprocess.Popen[str]) -> None:
            assert process.stdin is not None and process.stdout is not None
            while not stopped():
                try:
                    task = todo.get_nowait()
                except queue.Empty:
                    return
                process.stdin.write(json.dumps(task, ensure_ascii=False) + "\n")
                process.stdin.flush()
                line = process.stdout.readline()
                if not line:
                    print(f"a worker ended (exit {process.wait()}) on {task['tag']}", flush=True)
                    return
                done(task, json.loads(line))

        threads = [threading.Thread(target=feed, args=(p,)) for p in self.processes]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    def close(self) -> None:
        for process in self.processes:
            assert process.stdin is not None
            process.stdin.close()
            process.wait(60)


# --------------------------------------------------------------------------- run


def _load(name: str) -> Any:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def run(opts: argparse.Namespace) -> int:
    missing = [n for n in ("OPENAI_API_KEY", "OPENAI_INDEX_MODEL", "GLOSA_REF_PYTHON") if not os.environ.get(n)]
    if missing:
        print("missing environment variables: " + ", ".join(missing))
        return 1
    questions = [q for q in _load("questions.json") if not opts.types or q["type"] in opts.types]
    if opts.held_back != "all":
        questions = [q for q in questions if q["held_back"] == (opts.held_back == "only")]
    if opts.only:
        wanted = set(opts.only.split(","))
        questions = [q for q in questions if q["id"] in wanted or q["doc"] in wanted]
    if opts.sample:
        questions = random.Random(opts.sample).sample(questions, min(opts.sample, len(questions)))
    known = _load("documents.json")
    wrong = [
        doc
        for doc in sorted({q["doc"] for q in questions})
        if not (opts.docs / f"{doc}.pdf").is_file()
        or hashlib.sha256((opts.docs / f"{doc}.pdf").read_bytes()).hexdigest() != known[doc]["sha256"]
    ]
    if wrong:
        print("missing, or not the file the questions were written for: " + ", ".join(wrong))
        return 1
    out: Path = opts.out
    (out / "conversations").mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    finished = {r["tag"]: r for r in _rows(results) if "error" not in r or opts.keep_errors}
    lock = threading.Lock()

    def done(task: dict[str, Any], result: dict[str, Any]) -> None:
        if "error" in result and upstream.stopped:
            return  # not the tool's fault: asked again in the next run
        row = {k: v for k, v in task.items() if k not in ("url", "pdf", "library", "question")} | result
        with lock:
            finished[row["tag"]] = row
            with results.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
            note = row.get("error") or "ok"
            print(f"{time.strftime('%H:%M:%S')}  {row['seconds']:7.1f}s  {upstream.tokens / 1e6:6.2f}M tokens  {row['tag']}  {note}", flush=True)

    tools: dict[str, str | None] = {"glosa": str(opts.glosa.resolve()), "pageindex": None}
    for extra in opts.variant:  # NAME=SOURCE: another copy of glosa, asked over glosa's libraries
        name, _, source = extra.partition("=")
        tools[name] = source
    if opts.tools:
        tools = {name: tools[name] for name in opts.tools.split(",")}
    upstream = Upstream(
        out, max_tokens=opts.max_tokens, max_new_tokens=opts.max_new_tokens, concurrency=opts.calls
    )
    server = serve(upstream)
    port = server.server_address[1]

    def tag(tool: str, round_: int, kind: str, name: str) -> str:
        return f"{tool}~{opts.mode}~{round_}~{kind}~{name}"

    def tool_tasks(tool: str, round_: int, kind: str) -> list[dict[str, Any]]:
        owner = tool if tool == "pageindex" else "glosa"
        tasks = []
        for name in dict.fromkeys(q["doc" if kind == "index" else "id"] for q in questions):
            question = next(q for q in questions if name in (q["id"], q["doc"]))
            doc = question["doc"]
            label = tag(tool, round_, kind, name)
            if label in finished or (kind == "index" and owner != tool):
                continue
            task = {
                "tag": label, "tool": tool, "round": round_, "mode": opts.mode, "kind": kind, "doc": doc,
                "url": f"http://127.0.0.1:{port}/{label}/v1",
                "library": str(out / "libraries" / f"{owner}-{opts.mode}-{round_}" / doc),
            }  # fmt: skip
            if kind == "index":
                task["pdf"] = str((opts.docs / f"{doc}.pdf").resolve())
                task["mode"] = "standard" if doc in STANDARD_ONLY else opts.mode
            else:
                index = finished.get(tag(owner, round_, "index", doc), {})
                if "doc_id" not in index:
                    print(f"not asked, the document is not indexed: {label}")
                    continue
                task |= {"id": name, "question": question["question"], "doc_id": index["doc_id"]}
            tasks.append(task)
        random.Random(f"{tool}{round_}{kind}").shuffle(tasks)
        return tasks

    pools = {tool: Pool("pageindex" if source is None else "glosa", source, opts.jobs) for tool, source in tools.items()}
    try:
        for round_ in range(opts.first_round, opts.first_round + opts.rounds):
            for kind in ("index", "ask"):  # both tools at the same time, so both meet the same server
                threads = [
                    threading.Thread(
                        target=pools[tool].run,
                        args=(tool_tasks(tool, round_, kind), done, lambda: upstream.stopped),
                    )
                    for tool in tools
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
    finally:
        for pool in pools.values():
            pool.close()
        server.shutdown()
    print(f"{upstream.tokens:,} tokens so far" + (f"; stopped: {upstream.stopped}" if upstream.stopped else ""))
    return 1 if upstream.stopped else 0


# --------------------------------------------------------------------------- pack


def cited_pages(answer: str) -> list[int]:
    pages: set[int] = set()
    for spec in CITE.findall(answer):
        for part in re.findall(r"(\d+)(?:\s*[-\u2013]\s*(\d+))?", spec):
            first, last = int(part[0]), int(part[1] or part[0])
            pages.update(range(first, min(last, first + 50) + 1))
    return sorted(pages)


def pack(opts: argparse.Namespace) -> int:
    by_id = {q["id"]: q for q in _load("questions.json")}
    rows = [r for r in {r["tag"]: r for r in _rows(opts.out / "results.jsonl")}.values() if r["kind"] == "ask"]
    rng = random.Random(opts.seed)
    keys: dict[str, str] = {}
    items: dict[str, dict[str, Any]] = {}
    rng.shuffle(rows)
    for row in rows:
        if opts.match and not re.search(opts.match, row["tag"]):
            continue
        question = by_id[row["id"]]
        key = hashlib.sha256(f"{opts.seed}{row['tag']}".encode()).hexdigest()[:8]
        keys[key] = row["tag"]
        text = CITE.sub(lambda m: f" [p. {m[1]}]", row.get("answer") or "(no answer: the tool gave up)")
        item = items.setdefault(row["id"], {**{k: question[k] for k in (
            "id", "doc", "type", "question", "truth", "accept", "pages", "also_pages", "evidence")}, "answers": []})  # fmt: skip
        item["answers"].append({"key": key, "answer": text.strip()})
    folder = opts.out / "grading"
    folder.mkdir(exist_ok=True)
    ordered = sorted(items.values(), key=lambda item: (item["doc"], item["id"]))
    size = math.ceil(len(ordered) / opts.batches)
    for n in range(opts.batches):
        batch = ordered[n * size : (n + 1) * size]
        (folder / f"{opts.name}-{n + 1}.json").write_text(json.dumps(batch, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{opts.name}-{n + 1}.json: {len(batch)} questions, {sum(len(i['answers']) for i in batch)} answers")
    (opts.out / f"key-{opts.name}.json").write_text(json.dumps(keys), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------- score


def _sign_test(wins: int, losses: int) -> float:
    """Two-sided exact p for ``wins`` against ``losses`` (McNemar's test on discordant pairs)."""
    n, low = wins + losses, min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(low + 1)) / 2**n) if n else 1.0


def _bounds(differences: list[float], draws: int = 20_000) -> tuple[float, float]:
    """5% and 95% points of the mean difference, over resampled questions."""
    rng = random.Random(1)
    n = len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(draws))
    return means[int(0.05 * draws)], means[int(0.95 * draws) - 1]


def score(opts: argparse.Namespace) -> int:
    """``verdicts.json``: {tag: {"verdict": "right"|"incomplete"|"wrong", "made_up": bool,
    "bad_citation": bool}}: whether the answer states something the document does not, and
    whether a page it cites does not hold what it is cited for."""
    by_id = {q["id"]: q for q in _load("questions.json")}
    verdicts = json.loads((opts.out / "verdicts.json").read_text(encoding="utf-8"))
    rows = {r["tag"]: r for r in _rows(opts.out / "results.jsonl")}
    calls: dict[str, Counter[str]] = defaultdict(Counter)
    for call in _rows(opts.out / "calls.jsonl"):
        calls[call["tag"]].update(calls=1, tokens=call["total"], sent=call["sent"], cached=call["cached"])
    a, b = opts.pair.split(",")
    cells: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for tag, verdict in verdicts.items():
        row = rows[tag]
        if opts.match and not re.search(opts.match, tag):
            continue
        question = by_id[row["id"]]
        cited = set(cited_pages(row.get("answer") or ""))
        cells[row["id"]][row["tool"]].append({
            "right": verdict["verdict"] == "right", "verdict": verdict["verdict"],
            "made_up": bool(verdict["made_up"]), "bad_citation": bool(verdict["bad_citation"]),
            "no_citation": bool(question["type"] != "unanswerable" and not cited),
            "seconds": row["seconds"], **calls[tag],
        })  # fmt: skip
    paired = {qid: tools for qid, tools in cells.items() if len(tools.get(a, ())) == len(tools.get(b, ())) > 0}
    print(f"{len(paired)} questions answered equally often by both ({len(cells) - len(paired)} left out)")

    def mean(qids: list[str], tool: str, field: str) -> float:
        values = [float(cell.get(field, 0)) for qid in qids for cell in paired[qid][tool]]
        return sum(values) / len(values) if values else 0.0

    def compare(name: str, qids: list[str]) -> None:
        differences = [mean([q], a, "right") - mean([q], b, "right") for q in qids]
        low, high = _bounds(differences)
        wins, losses = sum(d > 0 for d in differences), sum(d < 0 for d in differences)
        print(
            f"{name:<14}{len(qids):>4} questions  right: {a} {mean(qids, a, 'right'):6.1%}  {b} {mean(qids, b, 'right'):6.1%}"
            f"  difference {100 * sum(differences) / len(qids):+5.1f} points (90% interval {100 * low:+.1f} to {100 * high:+.1f})"
            f"  better on {wins}, worse on {losses}, p = {_sign_test(wins, losses):.3f}"
        )

    everything = sorted(paired)
    compare("all", everything)
    for kind in sorted({by_id[q]["type"] for q in everything}):
        compare(kind, [q for q in everything if by_id[q]["type"] == kind])
    for field, form in (
        ("made_up", ".1%"), ("bad_citation", ".1%"), ("no_citation", ".1%"), ("seconds", ".1f"), ("calls", ".1f"), ("tokens", ",.0f"), ("cached", ",.0f"),
    ):  # fmt: skip
        print(f"{field:<16}{a} {mean(everything, a, field):{form}}   {b} {mean(everything, b, field):{form}}")
    for tool in (a, b):
        print(tool, dict(Counter(cell["verdict"] for q in everything for cell in paired[q][tool])))
    indexed: dict[str, Counter[str]] = defaultdict(Counter)
    for tag, row in rows.items():
        if row["kind"] == "index" and "doc_id" in row:
            indexed[row["tool"]].update(documents=1, seconds=row["seconds"], **calls[tag])
    for tool, total in indexed.items():
        print(f"indexing, {tool}: " + ", ".join(f"{k} {v:,.0f}" for k, v in total.items()))
    return 0


def _page_texts(library: Path) -> list[str]:
    """The stored page texts of the one document in a library of either tool."""
    if (library / "glosa.db").exists():
        db = sqlite3.connect((library / "glosa.db").resolve().as_uri() + "?mode=ro", uri=True)
        try:
            return [text for (text,) in db.execute("SELECT text FROM pages ORDER BY page")]
        finally:
            db.close()
    (pages,) = library.glob("docs/*/pages.json")
    return [page["markdown"] for page in json.loads(pages.read_text(encoding="utf-8"))]


def _lacks(text: str, other: str) -> list[str]:
    """Words of four or more letters or digits in ``other`` that ``text`` does not have.
    Spaces and hyphens do not count, so a word divided at a line end is found."""
    have = _GAPS.sub("", unicodedata.normalize("NFKC", text))
    words = re.findall(r"[^\W_]{4,}", unicodedata.normalize("NFKC", other))
    return [word for word in words if word not in have]


def texts(opts: argparse.Namespace) -> int:
    first, second = opts.pair.split(",")
    root = opts.out / "libraries"
    total: Counter[str] = Counter()
    print("words the one stored and the other did not (glued, garbled or lost)")
    for library in sorted((root / f"{first}-{opts.mode}-{opts.round}").iterdir()):
        other = root / f"{second}-{opts.mode}-{opts.round}" / library.name
        a, b = _page_texts(library), _page_texts(other)
        lacks = [_lacks(x, y) for x, y in zip(a, b)], [_lacks(y, x) for x, y in zip(a, b)]
        same = sum(not x and not y for x, y in zip(*lacks))
        total.update(pages=len(a), same=same, first=sum(map(len, lacks[0])), second=sum(map(len, lacks[1])))
        print(f"{library.name}: {len(a)}/{len(b)} pages, {same} with the same words")
        for name, missing in zip((first, second), lacks):
            found = Counter(word for page in missing for word in page)
            if found:
                pages = [n for n, page in enumerate(missing, 1) if page]
                print(f"    {name} lacks {found.total()} on {len(pages)} pages {pages[:5]}: "
                      + ", ".join(word[:40] for word, _ in found.most_common(6)))
    print(f"in all {total['pages']} pages, {total['same']} with the same words; "
          f"{first} lacks {total['first']} words, {second} {total['second']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("--docs", type=Path, required=True, help="folder with the PDFs")
    p.add_argument("--out", type=Path, required=True, help="folder for libraries and results")
    p.add_argument("--mode", choices=("flash", "standard"), default="flash")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--first-round", type=int, default=1)
    p.add_argument("--jobs", type=int, default=4, help="processes per tool")
    p.add_argument("--calls", type=int, default=48, help="model calls at once, both tools together")
    p.add_argument("--max-tokens", type=int, default=75_000_000)
    p.add_argument("--max-new-tokens", type=int, default=75_000_000, help="in this run alone")
    p.add_argument("--types", nargs="*", help="only questions of these types")
    p.add_argument("--only", help="question ids or documents, comma-separated")
    p.add_argument("--sample", type=int, help="this many questions, chosen at random")
    p.add_argument("--held-back", choices=("no", "only", "all"), default="no")
    p.add_argument("--tools", help="only these, comma-separated")
    p.add_argument("--glosa", type=Path, default=ROOT / "src", help="folder that holds the glosa package")
    p.add_argument("--variant", action="append", default=[], metavar="NAME=SOURCE")
    p.add_argument("--keep-errors", action="store_true", help="do not repeat what ended in an error")
    p = commands.add_parser("pack")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", default="round")
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--seed", default="glosa")
    p.add_argument("--match", help="only results whose tag matches this regular expression")
    p = commands.add_parser("score")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pair", default="glosa,pageindex")
    p.add_argument("--match")
    p = commands.add_parser("texts")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pair", default="glosa,pageindex")
    p.add_argument("--mode", default="flash")
    p.add_argument("--round", type=int, default=1)
    p = commands.add_parser("worker")
    p.add_argument("tool")
    opts = parser.parse_args()
    if opts.command == "worker":
        worker(opts.tool)
        return 0
    commands_ = {"run": run, "pack": pack, "score": score, "texts": texts}
    return commands_[opts.command](opts)


if __name__ == "__main__":
    raise SystemExit(main())
