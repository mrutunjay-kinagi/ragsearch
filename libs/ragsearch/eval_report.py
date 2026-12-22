"""
A retrieval evaluation report: one HTML page that says how well search finds the right records.

    python -m ragsearch.evaluation report claims.csv --cases cases.json
    python -m ragsearch.evaluation report contracts/ --cases cases.json --embedding-provider none

runs every case in each search mode the engine has, and writes ``ragsearch-eval-report.html``:
how often the right record came first or in the top k, which questions were missed, and how often a
miss came back without the weak-result flag. The data path is one file (a table such as a CSV, or a
document) or a folder of documents, as in ``setup()``. It uses ``search()`` only, so it makes no LLM
request; semantic and hybrid mode cost one embedding request per case each. With
``--embedding-provider none`` the engine is embedding-free (keyword search only), so the report needs
no key and no model download, on a folder or on a CSV alike.

From Python::

    from ragsearch.eval_report import write_retrieval_report
    report = write_retrieval_report(engine, cases, "report.html")

The page is self-contained (no scripts, no network) and holds your questions and, unless
``include_text=False``, the start of the top result for each. Treat it like the data it describes.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from .evaluation import _load_engine_factory, load_cases, run_retrieval_eval

MODES = ("semantic", "keyword", "hybrid")
DEFAULT_OUTPUT = "ragsearch-eval-report.html"
SNIPPET_CHARS = 160
_MODE_LABELS = {"semantic": "Semantic", "keyword": "Keyword", "hybrid": "Hybrid"}


class _RecordingEngine:
    """Passes ``search()`` through and keeps what it returned, so one search serves every measure."""

    def __init__(self, engine):
        self._engine = engine
        self.search_mode = getattr(engine, "search_mode", "semantic")
        self.calls: list[list[dict]] = []

    def search(self, query, top_k=5, **options):
        results = self._engine.search(query, top_k=top_k, **options)
        self.calls.append(results)
        return results


def _is_embedding_free(engine) -> bool:
    """True for an embedding-free engine (#182): keyword search only, no vector index."""
    return bool(
        getattr(
            engine,
            "embedding_free",
            getattr(engine, "embedding_model", None) is None and getattr(engine, "vector_db", None) is None,
        )
    )


def available_modes(engine) -> list[str]:
    """The search modes ``engine`` supports.

    An embedding-free engine is keyword only. Otherwise keyword and hybrid need the engine's
    keyword index; without one, only semantic search can be measured.
    """
    if _is_embedding_free(engine):
        return ["keyword"]
    return list(MODES) if getattr(engine, "lexical_index", None) is not None else ["semantic"]


def _expected_label(case: dict[str, Any]) -> str:
    parts = []
    text = case.get("expected_text") or []
    parts.extend([text] if isinstance(text, str) else [str(item) for item in text])
    ids = case.get("expected_record_ids")
    if ids not in (None, [], ()):
        ids = [ids] if isinstance(ids, int) else list(ids)
        parts.append("record " + ", ".join(str(item) for item in ids))
    return "; ".join(parts)


def build_retrieval_report(
    engine,
    cases: list[dict[str, Any]],
    modes: Optional[Sequence[str]] = None,
    k_values: Sequence[int] = (1, 3, 5),
    title: Optional[str] = None,
    data_label: Optional[str] = None,
    include_text: bool = True,
    generated_at: Optional[str] = None,
) -> dict[str, Any]:
    """Run ``cases`` in each of ``modes`` and return the numbers of the report as a JSON-safe dict.

    ``modes`` defaults to every mode the engine supports. Cases are those of
    ``ragsearch.evaluation.run_retrieval_eval``. Per mode the report has that function's hit rates
    and MRR, plus three counts from the agent toolkit's weak-result flag:

    - ``weak_flagged``: cases whose results were flagged as weak;
    - ``unflagged_misses``: cases with no right result in the top k and no flag. An agent has no
      sign that these results are wrong;
    - ``flagged_hits``: cases with a right result that were flagged anyway.

    The flag is a heuristic (see ``RagSearchToolkit``); the counts are None when the engine cannot be
    given a toolkit.
    """
    from .engine import RagSearchEngine

    supported = available_modes(engine)
    chosen = list(modes) if modes else supported
    for mode in chosen:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; use one of: {', '.join(MODES)}")
        if mode not in supported:
            if _is_embedding_free(engine):
                raise ValueError(
                    f"this engine is embedding-free (keyword search only), so mode {mode!r} is not "
                    "available; build it with an embedding provider to measure semantic or hybrid search"
                )
            raise ValueError(f"this engine has no keyword index, so mode {mode!r} is not available")
    if len(set(chosen)) != len(chosen):
        raise ValueError("modes must not repeat")
    try:
        toolkit = engine.as_tools()
    except Exception:  # noqa: BLE001 - a report without the flag is better than no report
        toolkit = None

    k_values = sorted({int(k) for k in k_values})
    report_cases = [
        {
            "query": str(case.get("query", "")).strip(),
            "expected": _expected_label(case),
            "ranks": {},
            "weak": {},
            "top_result": {},
            "top_source": {},
        }
        for case in cases
        if isinstance(case, dict)
    ]
    mode_summaries: dict[str, Any] = {}
    for mode in chosen:
        recorder = _RecordingEngine(engine)
        summary = run_retrieval_eval(recorder, cases, k_values=k_values, mode=mode)
        weak_flagged = unflagged_misses = flagged_hits = 0
        for entry, outcome, results in zip(report_cases, summary["results"], recorder.calls):
            rank = outcome["first_hit_rank"]
            entry["ranks"][mode] = rank
            reason = toolkit._weak_reason(entry["query"], mode, results) if toolkit is not None else ""
            entry["weak"][mode] = reason
            weak_flagged += bool(reason)
            unflagged_misses += rank is None and not reason
            flagged_hits += rank is not None and bool(reason)
            if include_text:
                text = RagSearchEngine._result_text(results[0].get("metadata") or {}) if results else ""
                text = " ".join(str(text).split())
                entry["top_result"][mode] = text[:SNIPPET_CHARS] + ("…" if len(text) > SNIPPET_CHARS else "")
                # On a folder index the file a result came from is half the answer to "what came
                # back instead", so the report names it beside the snippet.
                citation = (results[0].get("citation") or {}) if results else {}
                entry["top_source"][mode] = str(citation.get("source_path") or "")
        mode_summaries[mode] = {
            "hit_rate": summary["hit_rate"],
            "mrr": summary["mrr"],
            "missed": len(summary["missed_queries"]),
            "mean_result_tokens": summary["mean_result_tokens"],
            "mean_latency_ms": summary["mean_latency_ms"],
            "embedding_requests": summary["embedding_requests"],
            "weak_flagged": weak_flagged if toolkit is not None else None,
            "unflagged_misses": unflagged_misses if toolkit is not None else None,
            "flagged_hits": flagged_hits if toolkit is not None else None,
        }

    default_mode = getattr(engine, "search_mode", "semantic")
    first_k = str(k_values[0])
    # Best by MRR, then by the hit rate at the smallest k; the engine's own mode wins a tie.
    best_mode = max(
        chosen,
        key=lambda mode: (mode_summaries[mode]["mrr"], mode_summaries[mode]["hit_rate"][first_k], mode == default_mode),
    )
    index_data = getattr(engine, "index_data", None)
    embedding_free = _is_embedding_free(engine)
    source_paths = engine.source_paths() if callable(getattr(engine, "source_paths", None)) else []
    return {
        "title": title or "Retrieval evaluation",
        "generated_at": generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "data": {
            "label": data_label or str(getattr(engine, "file_name", "") or ""),
            "records": int(len(index_data)) if index_data is not None else None,
            "sources": [str(source) for source in source_paths],
            "embedding_free": embedding_free,
            "embedding_model": "" if embedding_free else str(getattr(engine, "embedding_model_id", "") or ""),
        },
        "total_cases": len(report_cases),
        "k_values": k_values,
        "modes": chosen,
        "default_mode": default_mode,
        "best_mode": best_mode,
        "summary": mode_summaries,
        "embedding_requests": sum(item["embedding_requests"] for item in mode_summaries.values()),
        "llm_requests": 0,
        "cases": report_cases,
    }


# --- rendering ---------------------------------------------------------------------------------

_CSS = """
:root{color-scheme:light;--surface:#ffffff;--panel:#f5f6f7;--text:#191919;--muted:#666666;--rule:#dcdfe3;
--series-semantic:#257de0;--series-keyword:#f47230;--series-hybrid:#00b894;--critical:#dc3c3d;--warning:#fbb315}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--surface:#191919;
--panel:#232323;--text:#efefef;--muted:#9c9c9c;--rule:#3a3a3a;--series-semantic:#338ced;--series-keyword:#e76624;
--series-hybrid:#00a888}}
:root[data-theme="dark"]{color-scheme:dark;--surface:#191919;--panel:#232323;--text:#efefef;--muted:#9c9c9c;
--rule:#3a3a3a;--series-semantic:#338ced;--series-keyword:#e76624;--series-hybrid:#00a888}
*{box-sizing:border-box}
body{margin:0;background:var(--surface);color:var(--text);font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:920px;margin:0 auto;padding:32px 20px 56px}
h1{font-size:1.9rem;line-height:1.15;margin:0 0 6px}
h2{font-size:1.2rem;margin:40px 0 10px}
p{margin:0 0 12px;max-width:70ch}
.meta,.note,figcaption{color:var(--muted);font-size:.9rem}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:20px 0 8px}
.tile{background:var(--panel);padding:16px;border-radius:6px}
.tile b{display:block;font-size:2rem;line-height:1.1;font-variant-numeric:tabular-nums}
.tile span{color:var(--muted);font-size:.9rem}
figure{margin:12px 0 0}
svg{width:100%;height:auto;display:block}
svg text{fill:var(--text);font:13px system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
svg .axis{fill:var(--muted)}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;margin:0 0 8px;padding:0;list-style:none;font-size:.9rem}
.swatch{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.93rem}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--rule);vertical-align:top}
th{color:var(--muted);font-weight:600;white-space:nowrap}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.miss{white-space:nowrap}.miss i{color:var(--critical);font-style:normal;font-weight:700}
.flag{white-space:nowrap;color:var(--muted);font-size:.85rem}
.snippet{color:var(--muted);font-size:.87rem;max-width:44ch;overflow-wrap:anywhere}
details{margin-top:12px}summary{cursor:pointer;color:var(--muted)}
"""


def _e(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _pct(value: float) -> str:
    return f"{round(float(value) * 100)}%"


def _count(part: int, total: int) -> str:
    return f"{part} of {total}"


def _bar_path(x: float, y: float, width: float, height: float) -> str:
    """A bar from the baseline at ``x`` with a rounded data end."""
    radius = min(4.0, height / 2, width)
    if width <= 0:
        return ""
    return (
        f"M{x:.1f},{y:.1f}h{width - radius:.1f}a{radius:.1f},{radius:.1f} 0 0 1 {radius:.1f},{radius:.1f}"
        f"v{height - 2 * radius:.1f}a{radius:.1f},{radius:.1f} 0 0 1 -{radius:.1f},{radius:.1f}h-{width - radius:.1f}z"
    )


def _chart(report: dict[str, Any]) -> str:
    modes, total = report["modes"], report["total_cases"]
    label_width, plot_width, value_width = 150, 400, 150
    bar, gap, group_gap, top = 16, 2, 16, 8
    group_height = len(modes) * bar + (len(modes) - 1) * gap
    height = top + len(report["k_values"]) * (group_height + group_gap) + 16
    parts = [
        f'<svg viewBox="0 0 {label_width + plot_width + value_width} {height}" role="img" '
        f'aria-label="Share of questions with the right record in the top results, by search mode">'
    ]
    for tick in (0, 0.5, 1):
        x = label_width + plot_width * tick
        parts.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{height - 18}" stroke="var(--rule)" stroke-width="1"/>')
        parts.append(f'<text class="axis" x="{x}" y="{height - 4}" text-anchor="middle">{_pct(tick)}</text>')
    y = top + group_gap / 2
    for k in report["k_values"]:
        label = "Right record first" if k == 1 else f"In the top {k}"
        parts.append(f'<text x="{label_width - 10}" y="{y + group_height / 2 + 4:.1f}" text-anchor="end">{label}</text>')
        for position, mode in enumerate(modes):
            rate = report["summary"][mode]["hit_rate"][str(k)]
            width = plot_width * rate
            bar_y = y + position * (bar + gap)
            hits = round(rate * total)
            tip = f"{_MODE_LABELS[mode]}, {label.lower()}: {_count(hits, total)} questions ({_pct(rate)})"
            path = _bar_path(label_width, bar_y, width, bar)
            parts.append(f"<g><title>{_e(tip)}</title>")
            # A transparent full-width target, so a short or empty bar can still be hovered.
            parts.append(f'<rect x="{label_width}" y="{bar_y}" width="{plot_width + value_width}" height="{bar}" fill="transparent"/>')
            if path:
                parts.append(f'<path d="{path}" fill="var(--series-{mode})"/>')
            parts.append(f'<text x="{label_width + width + 8:.1f}" y="{bar_y + bar - 3.5:.1f}">{_pct(rate)} · {_e(_MODE_LABELS[mode])}</text>')
            parts.append("</g>")
        y += group_height + group_gap
    parts.append("</svg>")
    return "".join(parts)


def _rank_cell(rank: Optional[int], weak: str) -> str:
    cell = '<span class="miss"><i aria-hidden="true">✕</i> missed</span>' if rank is None else str(rank)
    if weak:
        cell += ' <span class="flag">⚑ flagged weak</span>'
    return f'<td class="n">{cell}</td>'


def _case_rows(report: dict[str, Any], cases: list[dict[str, Any]], with_text: bool) -> str:
    shown = report["default_mode"] if report["default_mode"] in report["modes"] else report["modes"][0]
    rows = []
    for case in cases:
        cells = [f"<td>{_e(case['query'])}</td>", f"<td>{_e(case['expected'])}</td>"]
        cells += [_rank_cell(case["ranks"].get(mode), case["weak"].get(mode, "")) for mode in report["modes"]]
        if with_text:
            source = case.get("top_source", {}).get(shown, "")
            snippet = _e(case["top_result"].get(shown, ""))
            if source:
                snippet = f"<b>{_e(source)}</b> {snippet}" if snippet else f"<b>{_e(source)}</b>"
            cells.append(f'<td class="snippet">{snippet}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return "".join(rows)


def _case_table(report: dict[str, Any], cases: list[dict[str, Any]]) -> str:
    with_text = any(case["top_result"] for case in cases)
    shown = report["default_mode"] if report["default_mode"] in report["modes"] else report["modes"][0]
    head = "<th>Question</th><th>Expected</th>" + "".join(
        f'<th class="n">Rank, {_MODE_LABELS[mode].lower()}</th>' for mode in report["modes"]
    )
    if with_text:
        head += f"<th>Top result ({_MODE_LABELS[shown].lower()})</th>"
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{_case_rows(report, cases, with_text)}</tbody></table></div>'


def render_retrieval_report(report: dict[str, Any]) -> str:
    """Return the report of ``build_retrieval_report`` as one self-contained HTML page."""
    modes, total, summary = report["modes"], report["total_cases"], report["summary"]
    k_first, k_last = str(report["k_values"][0]), str(report["k_values"][-1])
    default = report["default_mode"] if report["default_mode"] in modes else modes[0]
    best = report["best_mode"]
    own = summary[default]

    def hits(mode: str, k: str) -> int:
        return round(summary[mode]["hit_rate"][k] * total)

    first_label = "first" if k_first == "1" else f"in the top {k_first}"
    headline = (
        f"{_MODE_LABELS[default]} search, this engine's default, put the right record {first_label} for "
        f"{_count(hits(default, k_first), total)} questions and in the top {k_last} for {_count(hits(default, k_last), total)}."
    )
    if best != default:
        headline += (
            f" {_MODE_LABELS[best]} search did better: {first_label} for {_count(hits(best, k_first), total)}, "
            f"in the top {k_last} for {_count(hits(best, k_last), total)}."
        )
    elif len(modes) > 1:
        headline += " No other mode did better."

    tiles = [
        (_pct(own["hit_rate"][k_first]), f"right record {first_label} ({_count(hits(default, k_first), total)})"),
        (_pct(own["hit_rate"][k_last]), f"right record in the top {k_last} ({_count(hits(default, k_last), total)})"),
        (f"{own['mrr']:.2f}", "mean reciprocal rank (1.00 is always first)"),
    ]
    if own["unflagged_misses"] is not None:
        tiles.append((str(own["unflagged_misses"]), "misses with no weak-result flag"))
    tile_html = "".join(f'<div class="tile"><b>{_e(value)}</b><span>{_e(label)}</span></div>' for value, label in tiles)

    legend = ""
    if len(modes) > 1:
        legend = '<ul class="legend">' + "".join(
            f'<li><span class="swatch" style="background:var(--series-{mode})"></span>{_MODE_LABELS[mode]}</li>' for mode in modes
        ) + "</ul>"

    def flag_cell(value: Optional[int]) -> str:
        return '<td class="n">n/a</td>' if value is None else f'<td class="n">{value}</td>'

    mode_rows = "".join(
        "<tr>"
        + f"<td>{_MODE_LABELS[mode]}{' (default)' if mode == report['default_mode'] else ''}</td>"
        + "".join(f'<td class="n">{_pct(summary[mode]["hit_rate"][str(k)])}</td>' for k in report["k_values"])
        + f'<td class="n">{summary[mode]["mrr"]:.2f}</td><td class="n">{summary[mode]["missed"]}</td>'
        + flag_cell(summary[mode]["unflagged_misses"])
        + flag_cell(summary[mode]["flagged_hits"])
        + f'<td class="n">{summary[mode]["mean_result_tokens"]:.0f}</td><td class="n">{summary[mode]["mean_latency_ms"]:.0f} ms</td>'
        + "</tr>"
        for mode in modes
    )
    mode_head = (
        "<th>Mode</th>"
        + "".join(f'<th class="n">{"First" if k == 1 else f"Top {k}"}</th>' for k in report["k_values"])
        + '<th class="n">MRR</th><th class="n">Missed</th><th class="n">Unflagged misses</th>'
        '<th class="n">Flagged hits</th><th class="n">Tokens</th><th class="n">Time</th>'
    )

    def worst(case: dict[str, Any]) -> tuple:
        ranks = [case["ranks"].get(mode) for mode in modes]
        return (-sum(rank is None for rank in ranks), -sum(rank or 0 for rank in ranks))

    problems = sorted((case for case in report["cases"] if any(case["ranks"].get(mode) != 1 for mode in modes)), key=worst)
    if problems:
        problem_html = (
            f"<p>{_count(len(problems), total)} questions did not get the right record first in every mode. Worst first.</p>"
            + _case_table(report, problems)
        )
    else:
        problem_html = "<p>Every question got the right record first in every mode. A harder set of questions would tell you more.</p>"

    data = report["data"]
    meta = [f"{total} questions"]
    if data.get("label"):
        meta.append(_e(data["label"]))
    if data.get("records") is not None:
        meta.append(f"{data['records']} indexed records")
    if data.get("sources"):
        count = len(data["sources"])
        meta.append(f"{count} source file" + ("s" if count != 1 else ""))
    if data.get("embedding_free"):
        meta.append("keyword only, no embeddings")
    elif data.get("embedding_model"):
        meta.append(_e(data["embedding_model"]))
    meta.append(_e(report["generated_at"]))
    step = 100 / total if total else 0
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_e(report['title'])}</title><style>{_CSS}</style></head><body><main>"
        f"<h1>{_e(report['title'])}</h1><p class=\"meta\">{' · '.join(meta)}</p>"
        f"<p>{_e(headline)}</p><div class=\"tiles\">{tile_html}</div>"
        f'<p class="note">The tiles are for {_MODE_LABELS[default].lower()} search. With {total} questions, one question is '
        f"{step:.0f} percentage points.</p>"
        "<h2>How often the right record was found</h2>"
        f"<figure>{legend}{_chart(report)}<figcaption>Share of the {total} questions. The table below has the same numbers.</figcaption></figure>"
        f'<h2>By search mode</h2><div class="scroll"><table><thead><tr>{mode_head}</tr></thead><tbody>{mode_rows}</tbody></table></div>'
        '<p class="note">Unflagged misses are questions with no right record in the results and no weak-result flag: an agent '
        "gets no sign that the results are wrong. Flagged hits had the right record and were flagged anyway.</p>"
        f"<h2>Questions to look at</h2>{problem_html}"
        f"<details><summary>All {total} questions</summary>{_case_table(report, report['cases'])}</details>"
        "<h2>How to read this</h2>"
        "<p>A result counts as right when it contains the expected text, or has an expected record id. Rank is the position of "
        "the first right result; “missed” means none in the top "
        f"{k_last}. Only search was measured, not the answers a model would write from the results.</p>"
        f"<p>This run made {report['embedding_requests']} embedding requests and no LLM requests. The weak-result flag is a "
        "heuristic from the ragsearch agent tools. Tokens and time are means per search; tokens are an estimate of what an agent "
        "would read.</p>"
        '<p class="note">Made with ragsearch.</p>'
        "</main></body></html>"
    )


def write_retrieval_report(engine, cases: list[dict[str, Any]], path, **options) -> dict[str, Any]:
    """Build the report, write its HTML to ``path`` and return the report dict. ``options`` as for ``build_retrieval_report``."""
    report = build_retrieval_report(engine, cases, **options)
    Path(path).write_text(render_retrieval_report(report), encoding="utf-8")
    return report


def _run_cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragsearch.evaluation report",
        description="Write an HTML report of how well search finds the right records for your questions. "
        "Makes no LLM request; semantic and hybrid mode cost one embedding request per case each. "
        "With --embedding-provider none the report is keyword only and needs no key.",
    )
    parser.add_argument(
        "data_path", nargs="?",
        help="File or folder to index: CSV, JSON, Parquet, PDF, DOCX, HTML, Markdown or text, "
        "or a folder of documents as one index",
    )
    parser.add_argument("--engine-factory", help="Instead of a file or folder: dotted path to a callable that returns an engine")
    parser.add_argument("--cases", required=True, help="JSON file of cases: query plus expected_text or expected_record_ids")
    parser.add_argument("--out", default=DEFAULT_OUTPUT, help=f"HTML file to write (default {DEFAULT_OUTPUT}); overwritten if it exists")
    parser.add_argument("--json", dest="json_path", help="Also write the report's numbers to this JSON file")
    parser.add_argument("--modes", help="Comma-separated modes to measure (default: every mode the engine has)")
    parser.add_argument("--k", default="1,3,5", help="Comma-separated k values (default 1,3,5)")
    parser.add_argument("--title", help="Title of the report")
    parser.add_argument("--no-text", action="store_true", help="Leave the text of the top results out of the report")
    parser.add_argument(
        "--embedding-provider", default="cohere",
        help="cohere (default), openai, ollama, sentence_transformers, or none for an embedding-free "
        "keyword-only report that needs no key",
    )
    parser.add_argument("--include", action="append", help="Folder only: glob a file must match to be indexed (repeatable)")
    parser.add_argument("--exclude", action="append", help="Folder only: glob that removes files from the index (repeatable)")
    parser.add_argument("--embedding-model", help="Embedding model name (provider default if omitted)")
    parser.add_argument("--embedding-base-url", help="Base URL for an OpenAI-compatible or Ollama embedding server")
    parser.add_argument("--embedding-api-key-env", help="Environment variable holding the embedding API key")
    parser.add_argument("--embeddings-dir", help="Directory for the embedding cache (default: ./embeddings)")
    args = parser.parse_args(argv)

    if bool(args.data_path) == bool(args.engine_factory):
        parser.error("give either a file or folder to index or --engine-factory")
    embedding_free = str(args.embedding_provider).strip().lower() == "none"
    if embedding_free and (args.embedding_model or args.embedding_base_url or args.embedding_api_key_env or args.embeddings_dir):
        parser.error(
            "--embedding-provider none is keyword only, so --embedding-model, --embedding-base-url, "
            "--embedding-api-key-env and --embeddings-dir cannot be used with it"
        )
    try:
        k_values = [int(value) for value in str(args.k).split(",") if value.strip()]
    except ValueError:
        parser.error("--k must be a comma-separated list of integers, e.g. 1,3,5")
    modes = [value.strip() for value in args.modes.split(",") if value.strip()] if args.modes else None
    cases = load_cases(Path(args.cases))
    try:
        if args.engine_factory:
            engine = _load_engine_factory(args.engine_factory)()
            data_label = None
        else:
            from .mcp_server import _api_key
            from .setup import setup

            engine = setup(
                Path(args.data_path),
                llm_provider=None,
                embeddings_dir=args.embeddings_dir,
                embedding_provider=None if embedding_free else args.embedding_provider,
                embedding_model_name=args.embedding_model,
                embedding_api_key=None
                if embedding_free
                else _api_key(args.embedding_provider, args.embedding_api_key_env, "embedding"),
                embedding_base_url=args.embedding_base_url,
                include=args.include,
                exclude=args.exclude,
            )
            data_label = Path(args.data_path).name or str(args.data_path)
        report = write_retrieval_report(
            engine, cases, args.out, modes=modes, k_values=k_values, title=args.title, data_label=data_label, include_text=not args.no_text
        )
    except ValueError as exc:
        message = str(exc)
        if "needs an API key" in message:
            message += "; or pass --embedding-provider none for a keyword-only report with no key"
        parser.error(message)
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    for mode in report["modes"]:
        numbers = report["summary"][mode]
        rates = " ".join(f"hit_rate@{k}={rate}" for k, rate in numbers["hit_rate"].items())
        print(f"{mode}: {rates} mrr={numbers['mrr']} missed={numbers['missed']} unflagged_misses={numbers['unflagged_misses']}")
    print(f"report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_cli(sys.argv[1:]))
