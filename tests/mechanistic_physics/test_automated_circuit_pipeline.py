from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread

import numpy as np
import pytest

from src.infosd.mechanistic_physics import automated_circuit_pipeline as a


@pytest.fixture
def service(monkeypatch):
    for name in (*a._KEYS, "TAVILY_API_KEY", "S2_API_KEY"):
        monkeypatch.setenv(name, "mock-" + name)
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, payload, status=200):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def do_GET(self):
            if self.path == "/v1/models":
                self.reply({"data": [{"id": "basic"}, {"id": "reasoning"}]})
            elif self.path.startswith("/graph/v1/paper/search?"):
                assert self.headers["x-api-key"] == "mock-S2_API_KEY"
                self.reply({"data": [{"title": "Paper", "externalIds": {"DOI": "fixture"}}]})
            else:
                self.reply({}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            auth = self.headers["Authorization"]
            if self.path == "/search":
                assert auth == "Bearer mock-TAVILY_API_KEY"
                self.reply({"results": [{"title": "Web"}]})
                return
            assert self.path == "/v1/chat/completions"
            assert body["model"] == "reasoning"
            alternate = auth == "Bearer mock-LIGHTING_API_KEY_ALT"
            calls.append(alternate)
            if not alternate:
                self.reply({}, self.server.status)
                return
            self.reply({"choices": [{"message": {"content": "ok"}}]})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", server, calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("status", [429, 500])
def test_relay(service, status):
    url, server, calls = service
    server.status = status
    client = a.LightingRelayClient(url, backoff=0)
    assert client.probe_models() == "reasoning"
    assert client.chat_completion([]) == "ok"
    assert calls == [False, True]


def test_literature(service):
    url, _, _ = service
    refs = a.TavilyS2LiteratureGrounder(tavily_base_url=url, s2_base_url=url).search("study")
    assert [c["title"] for c in refs] == ["Web", "Paper"]
    assert refs[1]["doi"] == "fixture"


def test_no_env(monkeypatch, capsys):
    for name in (
        "LIGHTING_API_KEY_ALT",
        "LIGHTING_BASE_URL",
        "TAVILY_API_KEY",
        "S2_API_KEY",
        "SEMANTIC_SCHOLAR_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LIGHTING_API_KEY", "private-fixture")
    with pytest.raises(EnvironmentError) as exc:
        a.run_automated_circuit_discovery({}, {}, ground=True)
    assert "LIGHTING_API_KEY_ALT" in str(exc.value)
    assert "SEMANTIC_SCHOLAR_API_KEY" in str(exc.value)
    assert "private-fixture" not in str(exc.value)
    assert capsys.readouterr() == ("", "")


def test_quarantine_and_hash():
    raw = dict(
        head=[dict(activation=2, Delta_ddG=5, rho=0.9, notes="ProteinGym"), "MegaScale"], de_novo_stability=12
    )
    safe = json.dumps(a.build_quarantined_dossier(raw)).lower()
    assert "activation" in safe
    assert all(k not in safe for k in ("megascale", "rho", "ddg", "proteingym", "stability"))
    commit = a.hash_hypothesis_commitment
    assert commit("pos", {"x": 0, "y": 1}) == commit("pos", {"y": 1, "x": 0})
    assert commit("pos", {}) != commit("pos+1", {})


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os')",
        "(lambda: 1)()",
        "hydro.__class__",
        "eval('1')",
        "exec('1')",
        "[x for x in hydro]",
        "open('x')",
        "np.exp(pos)",
        "pos**100",
        "pos[1]",
        "prefix_frac[-1]",
        "sum(pos, pos)",
        "1+" * 70 + "1",
    ],
)
def test_restricted_language(expr):
    with pytest.raises(ValueError):
        a.compile_restricted_predicate(expr)


def test_predicate_and_controls():
    fn = a.compile_restricted_predicate("where((pos > 0) and (hydro < 1), sigmoid(hydro), 0)")
    assert np.allclose(fn(pos=np.arange(3), hydro=np.zeros(3)), [0, 0.5, 0.5])
    result = a.run_pipeline_sanity_controls()
    assert result["planted_recovery_rate"] >= 0.8
    assert result["random_false_accept_rate"] == 0
    with pytest.raises(RuntimeError):
        a.run_pipeline_sanity_controls(
            proposals=dict.fromkeys(("bigram", "periodic", "repeat", "composition"), "0")
        )


def test_heldout_orchestration():
    rows = np.random.default_rng(0).integers(20, size=(16, 16))

    def rule(d):
        return d["prev_aa"] == 1

    src = "prev_aa == 1"
    measure = a._planted_measurement(rule)
    edits = a._edits(rows, np.random.default_rng(0))
    predictions = {
        k: a._effect_sign(rule(a._bindings(v)).mean() - rule(a._bindings(rows)).mean()) for k, v in edits.items()
    }

    class Relay:
        def chat_completion(self, messages):
            assert "megascale" not in json.dumps(messages).lower()
            return json.dumps(dict(predicate=src, predictions=predictions))

    report = a.run_automated_circuit_discovery(
        {"unit": {"megascale": 0.8, "mean": 0.2}},
        {"unit": dict(sequences=rows, measure=measure, replicas=[measure, measure])},
        client=Relay(),
    )
    row = report["hypotheses"][0]
    assert row["result"]["accepted"]
    assert row["result"]["fidelity_ci"] == [1.0, 1.0]
    assert row["result"]["replication"] == 1
    assert row["commitment"] == a.hash_hypothesis_commitment(src, predictions)


def test_head_projection_replacement():
    rows = np.random.default_rng(7).integers(20, size=(3, 8))
    model = a.build_backbone("dense_transformer", "p0056k", "ar").eval()
    measure = a.head_measurement(model, 0, 0, np.ones(64))
    actual, clean, abl, _ = measure(rows, np.zeros_like(rows))
    assert not np.array_equal(abl, clean)
    np.testing.assert_allclose(measure(rows, actual)[3], clean, atol=1e-7)


def test_unsupported_control_has_no_fidelity():
    rows = np.zeros((8, 6), dtype=int)
    result = a.evaluate_hypothesis_predicate(
        "0", sequences=rows, predictions={}, measure=a._planted_measurement(lambda d: d["pos"] < 0)
    )
    assert result["fidelity"] is None and not result["accepted"]


def test_natural_prevalence_ignores_padding():
    from src.infosd.mechanistic_physics.backbone_dissection import _split

    rows = _split(["AA", "CDEF", "KAA"])
    result = a.evaluate_hypothesis_predicate(
        "prev_aa == 0", sequences=rows, predictions={}, measure=a._planted_measurement(lambda d: d["prev_aa"] == 0)
    )
    assert result["prevalence"] == pytest.approx(2 / 9)
    assert result["mcc"] == 1 and result["f1"] == 1


def test_quarantine_allowlist_and_causal_reductions():
    raw = {
        "F_struct": {"L_cal": 3.9},
        "seen_pool_natural": {"scores": [0.1, 0.2]},
        "head": [{"activation": 1.5, "custom_label": 9.0}],
    }
    safe = a.build_quarantined_dossier(raw)
    assert "F_struct" not in safe and "seen_pool_natural" not in safe
    assert safe == {"head": [{"activation": 1.5}]}
    rows = np.array([[0, 1, 2, 3, 4]])
    bindings = a._bindings(rows)
    with pytest.raises(ValueError):
        a.compile_restricted_predicate("sum(prev_aa == 0)")(bindings)
    out = a.compile_restricted_predicate("sum(prefix_frac)")(bindings)
    assert out.shape == rows.shape
