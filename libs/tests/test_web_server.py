"""
Tests for the web server entry points: run() (non-blocking, for notebooks), serve() (blocking,
for scripts) and create_app() (the Flask app itself, for WSGI servers) (#98, #104).

Localhost by default, host/port parameters, the no-authentication warning, and the HTTP contracts.
Except for the subprocess script test, the server thread is replaced by a recorder, so no socket
is opened; the Flask app is exercised through Flask's test client.
"""

import importlib
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

# The web interface is the optional 'web' extra: pip install 'ragsearch[web]'.
# Without Flask these tests skip; test_optional_web_cohere.py covers the error path.
pytest.importorskip("flask", reason="the web extra is not installed")

from libs.ragsearch.setup import setup
from libs.tests.fakes import CannedLLMClient, KeywordEmbeddingModel

# Patch the module objects: ``libs.ragsearch.setup`` as an attribute path is the setup() function (#91).
ragsearch_setup_module = importlib.import_module("libs.ragsearch.setup")
ragsearch_engine_module = importlib.import_module("libs.ragsearch.engine")


class RecordingThread:
    """Stands in for threading.Thread: records how run() starts the server, without starting it."""

    started = []

    def __init__(self, target=None, kwargs=None, **_):
        self.target = target
        self.kwargs = kwargs or {}

    def start(self):
        RecordingThread.started.append(self)


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(ragsearch_setup_module, "CohereClient", lambda *args, **kwargs: object())
    monkeypatch.setattr(ragsearch_setup_module, "create_embedding_model", lambda **kwargs: KeywordEmbeddingModel(["harbour", "claim"]))
    monkeypatch.setattr(ragsearch_setup_module, "create_llm_client", lambda **kwargs: CannedLLMClient("Canned answer [1]."))
    monkeypatch.setattr(ragsearch_engine_module.threading, "Thread", RecordingThread)
    RecordingThread.started = []
    data_path = tmp_path / "claims.csv"
    data_path.write_text("claim_id,description\nC1,harbour claim\nC2,roof claim\n", encoding="utf-8")
    return setup(Path(data_path), llm_api_key="offline-key", embeddings_dir=str(tmp_path / "cache"))


def _started_server():
    assert len(RecordingThread.started) == 1
    return RecordingThread.started[0]


def test_run_listens_on_localhost_port_8080_by_default(engine):
    engine.run()

    server = _started_server()
    assert server.kwargs["host"] == "127.0.0.1"
    assert server.kwargs["port"] == 8080
    assert server.kwargs["use_reloader"] is False


def test_run_accepts_host_and_port(engine):
    engine.run(host="0.0.0.0", port=9001)

    server = _started_server()
    assert (server.kwargs["host"], server.kwargs["port"]) == ("0.0.0.0", 9001)


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.20"])
def test_run_warns_when_binding_beyond_localhost(engine, caplog, host):
    with caplog.at_level(logging.WARNING):
        engine.run(host=host)

    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any("no authentication" in message and host in message for message in warnings), warnings


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_run_does_not_warn_for_loopback_hosts(engine, caplog, host):
    with caplog.at_level(logging.WARNING):
        engine.run(host=host)

    assert not [record for record in caplog.records if "no authentication" in record.getMessage()]


@pytest.mark.parametrize("port", [0, 65536, -1, "8080"])
def test_run_rejects_invalid_ports(engine, port):
    with pytest.raises(ValueError, match="port"):
        engine.run(port=port)

    assert RecordingThread.started == []


def test_http_query_and_answer_contracts_are_unchanged(engine):
    engine.run()
    app = _started_server().target.__self__
    client = app.test_client()

    query = client.post("/query", json={"query": "harbour claim", "top_k": 1})
    assert query.status_code == 200
    assert set(query.get_json()) == {"results"}
    assert query.get_json()["results"][0]["claim_id"] == "C1"

    detailed = client.post("/query", json={"query": "harbour claim", "top_k": 1, "include_details": True})
    assert {"metadata", "citation", "similarity"} <= set(detailed.get_json()["results"][0])

    answer = client.post("/answer", json={"query": "harbour claim", "top_k": 1})
    assert answer.status_code == 200
    assert {"question", "answer", "results", "citations", "context"} <= set(answer.get_json())
    assert answer.get_json()["answer"] == "Canned answer [1]."

    assert client.post("/query", json={}).status_code == 400
    assert client.post("/answer", json={}).status_code == 400


class FakeApp:
    """Stands in for the Flask app create_app() returns: records how serve() runs it."""

    def __init__(self):
        self.run_kwargs = None
        self.run_thread = None

    def run(self, **kwargs):
        self.run_kwargs = kwargs
        self.run_thread = threading.current_thread()


def test_create_app_routes_via_test_client_without_starting_a_server(engine):
    from flask import Flask

    app = engine.create_app()

    assert isinstance(app, Flask)
    assert RecordingThread.started == []  # no server thread: a WSGI server or test client drives it
    assert engine.create_app() is not app  # each call builds a fresh app

    client = app.test_client()
    assert client.get("/").status_code == 200

    data_info = client.get("/data-info")
    assert data_info.status_code == 200
    assert data_info.get_json()["num_records"] == 2
    assert data_info.get_json()["columns"] == ["claim_id", "description"]

    query = client.post("/query", json={"query": "harbour claim", "top_k": 1})
    assert query.status_code == 200
    assert query.get_json()["results"][0]["claim_id"] == "C1"

    answer = client.post("/answer", json={"query": "harbour claim", "top_k": 1})
    assert answer.status_code == 200
    assert answer.get_json()["answer"] == "Canned answer [1]."

    assert client.post("/query", json={}).status_code == 400
    assert client.post("/answer", json={}).status_code == 400


def test_run_reuses_create_app(engine, monkeypatch):
    built = []
    original = engine.create_app

    def spy():
        app = original()
        built.append(app)
        return app

    monkeypatch.setattr(engine, "create_app", spy)
    engine.run()

    assert len(built) == 1
    assert _started_server().target.__self__ is built[0]


def test_serve_defaults_to_localhost_8080_and_blocks_on_app_run(engine, monkeypatch, caplog):
    fake_app = FakeApp()
    monkeypatch.setattr(engine, "create_app", lambda: fake_app)

    with caplog.at_level(logging.WARNING):
        engine.serve()  # returns only because FakeApp.run returns; a real app.run blocks here

    assert fake_app.run_kwargs == {"host": "127.0.0.1", "port": 8080, "use_reloader": False}
    assert fake_app.run_thread is threading.current_thread()  # blocking: no background thread
    assert RecordingThread.started == []
    assert not [record for record in caplog.records if "no authentication" in record.getMessage()]


def test_serve_accepts_host_and_port_and_warns_beyond_localhost(engine, monkeypatch, caplog):
    fake_app = FakeApp()
    monkeypatch.setattr(engine, "create_app", lambda: fake_app)

    with caplog.at_level(logging.WARNING):
        engine.serve(host="0.0.0.0", port=9001)

    assert fake_app.run_kwargs == {"host": "0.0.0.0", "port": 9001, "use_reloader": False}
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any("no authentication" in message and "0.0.0.0" in message for message in warnings), warnings


@pytest.mark.parametrize("port", [0, 65536, -1, "8080"])
def test_serve_rejects_invalid_ports(engine, monkeypatch, port):
    def forbidden():
        raise AssertionError("create_app must not be called for an invalid port")

    monkeypatch.setattr(engine, "create_app", forbidden)
    with pytest.raises(ValueError, match="port"):
        engine.serve(port=port)


# The script a user writes: fake providers, then serve() as the last line. The embedding model
# goes through a concurrent.futures pool, like the Cohere SDK does: that pool is what refused new
# work during interpreter shutdown and turned /query and /answer into HTTP 500s when run() was
# the last line of a script (#98). serve() blocks, so the interpreter never starts shutting down.
SCRIPT = """
import concurrent.futures
import sys
from pathlib import Path

import pandas as pd

from ragsearch.engine import RagSearchEngine
from ragsearch.vector_db import VectorDB

POOL = concurrent.futures.ThreadPoolExecutor(max_workers=2)


class FakeEmbeddingResponse:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class PoolEmbeddingModel:
    model_name = "pool-keyword"

    def embed(self, texts):
        def work():
            return [
                [0.1, float(str(text).lower().count("harbour")), float(str(text).lower().count("claim"))]
                for text in texts
            ]

        return FakeEmbeddingResponse(POOL.submit(work).result())


class CannedLLMClient:
    def generate(self, prompt, **kwargs):
        return "Canned answer [1]."


engine = RagSearchEngine(
    data=pd.DataFrame({"claim_id": ["C1", "C2"], "description": ["harbour claim", "roof claim"]}),
    embedding_model=PoolEmbeddingModel(),
    llm_client=CannedLLMClient(),
    vector_db=VectorDB(embedding_dim=3),
    save_dir=str(Path(sys.argv[2]) / "embeddings"),
    file_name="claims.csv",
)
engine.serve(port=int(sys.argv[1]))
"""


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _request(port, path, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, {}


def test_serve_as_last_line_of_a_script_answers_and_stops_cleanly_on_ctrl_c(tmp_path):
    # A subprocess, because the #98 failure depends on interpreter shutdown: in-process, the
    # test runner keeps the interpreter alive and run() looks fine.
    script = tmp_path / "serve_script.py"
    script.write_text(SCRIPT, encoding="utf-8")
    port = _free_port()
    repo_root = Path(__file__).resolve().parents[2]
    env = {"PYTHONPATH": str(repo_root / "libs"), "PATH": os.environ.get("PATH", ""), "OPENBLAS_NUM_THREADS": "1"}
    if "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    log_path = tmp_path / "child.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-W", "ignore", str(script), str(port), str(tmp_path)],
            cwd=tmp_path,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 60
        while True:
            if process.poll() is not None:
                raise AssertionError(f"serve() script exited early ({process.returncode}):\n{log_path.read_text()}")
            try:
                status, _ = _request(port, "/data-info")
            except OSError:
                status = None
            if status == 200:
                break
            assert time.monotonic() < deadline, f"server never came up:\n{log_path.read_text()}"
            time.sleep(0.2)

        # Blocking: the script is still running, parked inside serve().
        assert process.poll() is None

        status, body = _request(port, "/query", {"query": "harbour claim", "top_k": 1})
        assert status == 200, log_path.read_text()
        assert body["results"][0]["claim_id"] == "C1"

        status, body = _request(port, "/answer", {"query": "harbour claim", "top_k": 1})
        assert status == 200, log_path.read_text()
        assert body["answer"] == "Canned answer [1]."

        process.send_signal(signal.SIGINT)  # Ctrl+C
        assert process.wait(timeout=15) == 0, log_path.read_text()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=15)
