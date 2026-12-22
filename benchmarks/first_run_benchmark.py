"""
First-run benchmark: what the embedding-free path costs before the first cited result.

It measures the environment it runs in, so run it with the Python of a fresh
virtual environment that has ragsearch installed the way a new user would:

    python -m venv /tmp/ragsearch-venv
    /tmp/ragsearch-venv/bin/pip install ragsearch        # add [mcp] for the MCP timings
    /tmp/ragsearch-venv/bin/python benchmarks/first_run_benchmark.py --json first-run.json

Measured, each as repeated subprocess runs with every run reported:

- install footprint: the number of distributions in site-packages and their
  total size on disk (the venv's own pip and setuptools are counted too, and
  named in the output, so the count can be adjusted);
- time to first cited result, embedding-free: a fresh Python process that
  builds an embedding-free engine over a small folder of documents and runs
  one keyword search, timed from process start until the cited result is
  printed. No API key, no model download, no cache;
- MCP start, when the ``mcp`` extra is installed: a fresh
  ``python -m ragsearch.mcp_server <folder>`` process, timed from process
  start until the ``initialize`` response, then ``tools/list`` and one
  ``search`` call. The first run in a fresh environment is the cold start;
  later runs are warm. Installing the package itself (pip or uvx resolving
  and downloading) is not included; time that separately if you need it.

The sample folder is three short documents written to a temporary directory,
the same shape as examples/folder_cited_search.py. Timings on a shared or
loaded machine are noisy: the script reports every run and the median, and
the docs page records the machine it ran on.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

SAMPLE_DOCS = {
    "policies/home-cover.md": (
        "# Home cover\n\n"
        "Water damage from a burst pipe is covered up to the policy limit. "
        "Report a burst pipe within 30 days and keep the plumber invoice.\n"
    ),
    "policies/auto-cover.md": (
        "# Auto cover\n\n"
        "Windshield damage from road debris is not covered unless glass "
        "coverage was bought. Rear-end collision damage is covered.\n"
    ),
    "guides/claims.md": (
        "# Filing a claim\n\n"
        "File a claim with the claim id, photos of the damage and any "
        "invoice. Most claims are decided within ten working days.\n"
    ),
}
QUERY = "burst pipe water damage"

FIRST_CITED_SNIPPET = """
import json
import sys

from ragsearch import setup

engine = setup(sys.argv[1], llm_provider=None, embedding_provider=None)
results = engine.search(sys.argv[2], top_k=3)
top = results[0]
print(json.dumps({
    "source_path": top["citation"]["source_path"],
    "excerpt": " ".join(top["citation"]["excerpt"].split()),
    "results": len(results),
}))
"""


def write_sample_folder(root: Path) -> Path:
    for relative, text in SAMPLE_DOCS.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def site_packages_stats(site_packages: Path) -> Dict[str, object]:
    """Distribution count and total size of one site-packages directory."""
    distributions = sorted(
        entry.name[: -len(".dist-info")].rsplit("-", 1)[0]
        for entry in site_packages.iterdir()
        if entry.name.endswith(".dist-info")
    )
    total_bytes = sum(
        path.stat().st_size for path in site_packages.rglob("*") if path.is_file() and not path.is_symlink()
    )
    return {
        "site_packages": str(site_packages),
        "distributions": len(distributions),
        "distribution_names": distributions,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1_000_000, 1),
    }


def find_site_packages() -> Path:
    import sysconfig

    return Path(sysconfig.get_paths()["purelib"])


def summarise(runs: Sequence[float]) -> Dict[str, object]:
    return {
        "runs_seconds": [round(run, 3) for run in runs],
        "median_seconds": round(statistics.median(runs), 3) if runs else None,
        "min_seconds": round(min(runs), 3) if runs else None,
        "max_seconds": round(max(runs), 3) if runs else None,
    }


def _clean_env() -> Dict[str, str]:
    """The embedding-free path needs no provider key; prove it by removing them."""
    env = dict(os.environ)
    for name in list(env):
        if name.endswith("_API_KEY") or name in ("OPENAI_API_KEY", "COHERE_API_KEY"):
            del env[name]
    return env


def time_first_cited(folder: Path, repeats: int) -> Dict[str, object]:
    runs: List[float] = []
    outcome: Optional[dict] = None
    for _ in range(repeats):
        start = time.perf_counter()
        completed = subprocess.run(
            [sys.executable, "-c", FIRST_CITED_SNIPPET, str(folder), QUERY],
            capture_output=True,
            text=True,
            env=_clean_env(),
            timeout=120,
        )
        runs.append(time.perf_counter() - start)
        if completed.returncode != 0:
            raise RuntimeError(f"first cited result run failed: {completed.stderr.strip()[-500:]}")
        outcome = json.loads(completed.stdout.strip().splitlines()[-1])
    return {**summarise(runs), "query": QUERY, "top_result": outcome}


def _mcp_request(process: subprocess.Popen, request_id: int, method: str, params: dict) -> dict:
    process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}) + "\n")
    process.stdin.flush()
    while True:
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(f"MCP server closed stdout during {method}")
        message = json.loads(line)
        if message.get("id") == request_id:
            return message


def time_mcp_start(folder: Path, repeats: int) -> Dict[str, object]:
    """Cold is run 1 in this process's environment; the rest are warm starts."""
    initialise_runs: List[float] = []
    search_runs: List[float] = []
    tools: List[str] = []
    for _ in range(repeats):
        start = time.perf_counter()
        process = subprocess.Popen(
            [sys.executable, "-m", "ragsearch.mcp_server", str(folder)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_clean_env(),
        )
        try:
            _mcp_request(
                process,
                1,
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "first-run-benchmark", "version": "0"},
                },
            )
            initialise_runs.append(time.perf_counter() - start)
            process.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
            process.stdin.flush()
            listed = _mcp_request(process, 2, "tools/list", {})
            tools = [tool["name"] for tool in listed["result"]["tools"]]
            search_start = time.perf_counter()
            called = _mcp_request(
                process, 3, "tools/call", {"name": "search", "arguments": {"query": QUERY, "top_k": 3}}
            )
            search_runs.append(time.perf_counter() - search_start)
            if called["result"].get("isError"):
                raise RuntimeError(f"MCP search returned an error: {called['result']}")
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
    return {
        "initialize": summarise(initialise_runs),
        "cold_initialize_seconds": round(initialise_runs[0], 3) if initialise_runs else None,
        "warm_initialize": summarise(initialise_runs[1:]),
        "search_call": summarise(search_runs),
        "tools": tools,
    }


def run(repeats: int, include_mcp: bool) -> Dict[str, object]:
    import platform

    result: Dict[str, object] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "install": site_packages_stats(find_site_packages()),
    }
    with tempfile.TemporaryDirectory(prefix="ragsearch-first-run-") as tmp:
        folder = write_sample_folder(Path(tmp) / "docs")
        result["first_cited_embedding_free"] = time_first_cited(folder, repeats)
        if include_mcp:
            try:
                import mcp  # noqa: F401
            except ImportError:
                result["mcp"] = {"skipped": "the mcp extra is not installed in this environment"}
            else:
                result["mcp"] = time_mcp_start(folder, repeats)
    return result


def format_report(result: Dict[str, object]) -> str:
    install = result["install"]
    first = result["first_cited_embedding_free"]
    lines = [
        f"Python {result['python']} on {result['platform']} ({result['machine']})",
        f"Install: {install['distributions']} distributions, {install['total_mb']} MB in site-packages",
        f"Time to first cited result (embedding-free): median {first['median_seconds']}s "
        f"over runs {first['runs_seconds']}; top result {first['top_result']['source_path']}",
    ]
    mcp = result.get("mcp")
    if isinstance(mcp, dict) and "initialize" in mcp:
        lines.append(
            f"MCP initialize: cold {mcp['cold_initialize_seconds']}s, "
            f"warm median {mcp['warm_initialize']['median_seconds']}s over runs "
            f"{mcp['warm_initialize']['runs_seconds']}; tools {', '.join(mcp['tools'])}"
        )
        lines.append(f"MCP search call: median {mcp['search_call']['median_seconds']}s")
    elif isinstance(mcp, dict):
        lines.append(f"MCP: skipped, {mcp['skipped']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark the embedding-free first run and MCP start.")
    parser.add_argument("--repeats", type=int, default=5, help="runs per timing (default 5)")
    parser.add_argument("--no-mcp", action="store_true", help="skip the MCP start timings")
    parser.add_argument("--json", dest="json_path", help="also write the results to this file as JSON")
    args = parser.parse_args(argv)

    result = run(args.repeats, include_mcp=not args.no_mcp)
    print(format_report(result))
    if args.json_path:
        Path(args.json_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
