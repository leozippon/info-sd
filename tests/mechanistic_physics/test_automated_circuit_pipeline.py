from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead, RemoteDisconnected
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Barrier, Thread
from urllib.error import HTTPError, URLError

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
    assert calls == [False, True]
    assert client.chat_completion([]) == "ok"
    assert calls == [False, True] * 2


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
        k: a._effect_sign(rule(a._bindings(v)).mean() - rule(a._bindings(rows)).mean())
        for k, v in edits.items()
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
        "prev_aa == 0",
        sequences=rows,
        predictions={},
        measure=a._planted_measurement(lambda d: d["prev_aa"] == 0),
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


def test_opt_in_defaults_and_relay_priority(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LIGHTING_API_KEY", "existing")
    monkeypatch.delenv("LIGHTING_API_KEY_ALT", raising=False)
    defaults = tmp_path / "mock-settings"
    defaults.write_text("""# a comment
LIGHTING_API_KEY=replaced
LIGHTING_API_KEY_ALT='mock=alternate'
""")
    a.load_dotenv_defaults(defaults)
    assert capsys.readouterr() == ("", "")
    calls = []

    def request(url, headers, payload):
        if payload is None:
            return dict(data=[dict(id=name) for name in reversed(a.PREFERRED_MODELS)])
        calls.append((payload["model"], headers["Authorization"], payload["max_tokens"]))
        if len(calls) == 1:
            raise URLError("offline")
        if len(calls) == 2:
            raise TimeoutError
        msg = {3: dict(refusal="no", content="no"), 4: dict(content=" ")}.get(len(calls), dict(content="ok"))
        return dict(choices=[dict(message=msg, finish_reason="length" if len(calls) == 5 else "stop")])

    monkeypatch.setattr(a, "_request", request)
    client = a.LightingRelayClient("https://mock.invalid", backoff=0)
    assert client.chat_completion([]) == "ok"
    assert client.last_model == a.PREFERRED_MODELS[2]
    assert client.fallback_models == list(a.PREFERRED_MODELS)
    assert calls == [
        (m, "Bearer " + k, 8192) for m in a.PREFERRED_MODELS[:3] for k in ("existing", "mock=alternate")
    ]
    assert a.extract_json_payload('<think>not JSON</think>\n```json\n{"value": 1}\n```') == {"value": 1}
    with pytest.raises(ValueError):
        a.extract_json_payload("[]")


def test_redirect_credentials():
    from urllib.request import Request

    req = Request("https://mock.invalid/a", headers={"Authorization": "secret", "X-Api-Key": "secret"})

    def redirected(url, status):
        return a._SafeRedirectHandler().redirect_request(req, None, status, "", {}, url)

    for status in (301, 302, 303, 307, 308):
        assert redirected("https://mock.invalid:443/b", status).get_header("Authorization") == "secret"
        assert not redirected("https://else.invalid/b", status).headers
        assert not redirected("https://mock.invalid:444/b", status).headers
        assert redirected("http://mock.invalid/b", status) is None


def test_literature_pacing_dedup_and_classification(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "mock")
    monkeypatch.setenv("S2_API_KEY", "mock")
    times = []
    clock = [0.0]
    monkeypatch.setattr(a.time, "monotonic", lambda: clock[0])

    def sleep(t):
        clock[0] += t

    monkeypatch.setattr(a.time, "sleep", sleep)

    def request(url, headers, payload):
        if payload:
            return {"results": [dict(title="Salt bridges in proteins!", url="mock")]}
        times.append(clock[0])
        if len(times) <= 2:
            raise HTTPError("", 429, "", {}, None)
        return {"data": [dict(title="Salt bridges in proteins", externalIds=dict(DOI="test"))]}

    monkeypatch.setattr(a, "_request", request)
    refs = a.TavilyS2LiteratureGrounder().search_multi(["salt", "ion"])
    assert times == [0, 1.25, 3.25, 4.5]
    assert len(refs) == 1 and refs[0]["doi"] == "test"
    report = a.classify_circuit_novelty("salt(-1,-4)", refs)
    assert report["category"] == "echoed_canonical" and report["matched_citations"]
    assert a.classify_circuit_novelty("scos(1,-1,8)", refs)["category"] == "candidate_uncatalogued"


def test_whole_cluster_partition():
    from src.infosd.mechanistic_physics.backbone_dissection import _split

    split = _split(["AAA"] * 40)
    split.cluster_ids = np.arange(40) // 2
    parts = a.partition_train_clusters(split)
    assert [len(set(s.cluster_ids)) for s in parts] == [4, 10, 3, 3]
    assert len(set.union(*(set(s.cluster_ids) for s in parts))) == 20
    for one, two in zip(parts, a.partition_train_clusters(split), strict=True):
        np.testing.assert_array_equal(one.seq_ids, two.seq_ids)
        assert np.all(np.diff(one.seq_ids) > 0)
    with pytest.raises(ValueError):
        a.partition_train_clusters(split.prefix(6))


def _bundle(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(3, size=(48, 24))
    x[:, 0] = 21
    y = a.planted_values("composition", x).ravel()
    grid = np.linspace(-1, 1, 5)
    return dict(
        input_ids=x,
        scored_mask=x != 20,
        y=y,
        cluster_ids=np.repeat(np.arange(len(x)) + seed * len(x), 24),
        clean_loss=y * 0,
        loss_grid=grid,
        loss_values=(y[:, None] - grid) ** 2,
        edit_effects=dict.fromkeys(a.EDIT_NAMES, 0.0),
    )


def test_quarantined_dossier_and_validation():
    dossier = a.build_circuit_dossier(_bundle(1), objective="ar", unit=dict(index=2, layer=0))
    assert len(json.dumps(dossier, separators=(",", ":"))) < 16384
    for pair in dossier["aa_enrichment"]["pair_summaries"]:
        assert len(pair["sv"]) == 4 and np.shape(pair["u"]) == (4, 20)
        assert all(cell["n"] >= 32 for cell in pair["top_pos"])
    assert len(dossier["aa_enrichment"]["pair_summaries"]) == 2
    for bad in (
        {"unit": {"mean": 1}},
        {"activation": {"mean": True}},
        {"activation": {"std": float("nan")}},
        {"lag_profile": {"support": [31]}},
        {"F": 0},
        {"unit": {"layer": "1"}},
    ):
        with pytest.raises(ValueError):
            a.QuarantinedDossier(bad)


def test_refinement_seal_and_untouched_selection(tmp_path):
    seen = []

    class Client:
        def chat_completion(self, messages):
            seen.append(len(messages))
            assert "circuit-secret" not in json.dumps(messages)
            src = ["pos", "frac(2,-12,-1)"][len(seen) - 1]
            return json.dumps(
                dict(
                    candidates=[
                        dict(predicate_src=s, edit_predictions=dict.fromkeys(a.EDIT_NAMES, 0))
                        for s in (src, src)
                    ]
                )
            )

    class Spec(dict):
        def __getitem__(self, key):
            if key == "select":
                assert len(seen) == 2
            return super().__getitem__(key)

    spec = Spec(
        circuit_id="circuit-secret",
        objective="ar",
        dossier=a.build_circuit_dossier(_bundle(0)),
        fit=_bundle(1),
        val=_bundle(2),
        select=_bundle(3),
    )
    (row,) = a.run_three_round_refinement([spec], Client())
    assert row["eligible"] and seen == [2, 4] and row["link_type"] == "affine"
    assert row["trace"][0]["feedback"][1] == {"invalid": 1, "error": "Duplicate candidate"}
    assert row["select_metrics"]["fidelity_mean"] > 0.999
    path = tmp_path / "manifest.json"
    digest = a.seal_precommitment_manifest(dict(circuits=[row]), path)
    assert a.verify_precommitment_manifest(path, digest) == dict(circuits=[row])
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        a.verify_precommitment_manifest(path, digest)


def test_refinement_rejects_missing_causal_evidence():
    class Client:
        def chat_completion(self, messages):
            return json.dumps(
                dict(
                    candidates=[
                        dict(predicate_src="frac(2,-12,-1)", edit_predictions=dict.fromkeys(a.EDIT_NAMES, 0))
                    ]
                )
            )

    select = _bundle(3)
    select.pop("loss_values")
    spec = dict(
        objective="ar",
        dossier=a.build_circuit_dossier(_bundle(0)),
        fit=_bundle(1),
        val=_bundle(2),
        select=select,
    )
    (row,) = a.run_three_round_refinement([spec], Client())
    assert not row["eligible"] and len(row["trace"]) == 1
    with pytest.raises(ValueError):
        a.evaluate_candidate_on_calibration("pos / 0", spec["fit"], spec["val"])


def test_independent_controls():
    report = a.run_upgraded_sanity_controls()
    assert report["n_rules"] == 12 and report["n_null"] == 300
    assert report["oracle_recovery_rate"] == 1 and report["blind_recovery_rate"] >= 0.8
    assert report["leak_accepts"] == 0 and report["random_false_accept_rate"] == 0


def test_all_rounds_precede_selection_and_weak_edits_are_excluded():
    history = []

    class Relay:
        def chat_completion(self, messages):
            history.append(len(messages))
            src = ["charge(-3)", "aa(-1,2)", "frac(2,-12,-1)"][len(history) - 1]
            signs = dict.fromkeys(a.EDIT_NAMES, 0)
            signs["charge_swap"] = 1
            return json.dumps(dict(candidates=[dict(predicate_src=src, edit_predictions=signs)]))

    def selection():
        assert history == [2, 4, 6]
        return _bundle(3)

    spec = dict(
        objective="ar",
        dossier=a.build_circuit_dossier(_bundle(0)),
        fit=_bundle(1),
        val=_bundle(2),
        select=selection,
    )
    (row,) = a.run_three_round_refinement([spec], Relay())
    assert row["eligible"] and "charge_swap" not in row["edit_predictions"]
    assert row["select_metrics"]["skill"] > 0.99
    with pytest.raises(ValueError, match="Overlapping"):
        a.run_three_round_refinement([dict(spec, val=spec["fit"])], Relay())


def test_masked_prior_observable_and_exact_measured_calibration():
    from src.infosd.mechanistic_physics.circuit_dsl import ObservableContext, compile_predicate

    def bundle(seed):
        rng = np.random.default_rng(seed)
        ids = rng.integers(20, size=(48, 14))
        mask = rng.random(ids.shape) < 0.15
        ids[mask] = 21
        probs = rng.dirichlet(np.ones(20), size=ids.shape)
        ctx = ObservableContext.from_input_ids(ids, "mlm_15", mask, prior_probs=probs)
        y = compile_predicate("prior_ent()+prior_p(1)", "mlm_15").eval_numpy(ctx)[mask]

        def measure(pred, mu):
            return dict(clean=np.zeros_like(y), abl_mean=(y - mu) ** 2, repl=(y - pred) ** 2)

        return dict(
            input_ids=ids,
            scored_mask=mask,
            y=y,
            cluster_ids=np.nonzero(mask)[0] + seed * len(ids),
            prior_probs=probs[mask],
            measure=measure,
        )

    fit, val = bundle(0), bundle(1)
    result = a.evaluate_candidate_on_calibration("prior_ent()+prior_p(1)", fit, val, objective="mlm_15")
    assert result["val_metrics"]["fidelity_mean"] > 0.999
    val["input_ids"][val["scored_mask"]] = 0
    with pytest.raises(ValueError, match="masked"):
        a.evaluate_candidate_on_calibration("prior_ent()", fit, val, objective="mlm_15")


def test_request_timeout(monkeypatch):
    from io import BytesIO

    class Opener:
        def open(self, req, timeout):
            timeouts.append(timeout)
            return BytesIO(b"{}")

    timeouts = []
    monkeypatch.setattr(a, "build_opener", lambda handler: Opener())
    a._request("https://mock.invalid", {})
    a._request("https://mock.invalid", {}, timeout=7)
    assert timeouts == [180, 7]


@pytest.fixture
def relay(monkeypatch):
    for key in a._KEYS:
        monkeypatch.setenv(key, "mock")
    return a.LightingRelayClient("https://mock.invalid", backoff=0)


def test_relay_parameter_rejection_model_fallback_and_parts(monkeypatch, relay):
    calls = []

    def request(url, headers, payload):
        if payload is None:
            return dict(data=[dict(id=m) for m in a.PREFERRED_MODELS])
        calls.append((payload["model"], "temperature" in payload))
        if len(calls) <= 4:
            raise HTTPError("", [400, 400, 404, 422][len(calls) - 1], "", {}, None)
        content = [dict(type="text", text="o"), dict(type="image"), dict(text="k")]
        return dict(model="serving-model", choices=[dict(message=dict(content=content))])

    monkeypatch.setattr(a, "_request", request)
    first, second, third = a.PREFERRED_MODELS[:3]
    assert relay.probe_models() == third
    assert calls == [(first, True), (first, False), (second, True), (third, True), (third, False)]
    assert relay.chat_completion([]) == "ok" and relay.last_model == "serving-model"
    assert calls[-1] == (third, True)


def test_relay_malformed_and_disconnected(monkeypatch, relay):
    relay.fallback_models = list(a.PREFERRED_MODELS)
    responses = iter(
        [
            RemoteDisconnected(),
            IncompleteRead(b""),
            ConnectionResetError(),
            json.JSONDecodeError("invalid", "", 0),
            None,
            [],
            dict(choices=[None]),
            dict(choices=[dict(message="bad")]),
            dict(choices=[dict(message=dict(content=[]))]),
            dict(choices=[dict(message=dict(content="ok"))]),
        ]
    )

    def request(*args):
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(a, "_request", request)
    assert relay.chat_completion([], model=relay.fallback_models[0]) == "ok"
    monkeypatch.setattr(a, "_request", lambda *args: {})
    with pytest.raises(RuntimeError, match="probe exhausted"):
        relay.probe_models()
    with pytest.raises(RuntimeError, match="retries exhausted"):
        relay.chat_completion([], model="mock")
    assert relay.last_model is None


def test_shared_relay_keeps_worker_model(monkeypatch, relay):
    barrier = Barrier(2)
    monkeypatch.setattr(a, "_request", lambda *args: dict(choices=[dict(message=dict(content="ok"))]))

    def answer(name):
        relay.chat_completion([], model=name)
        barrier.wait(timeout=5)
        return relay.last_model

    with ThreadPoolExecutor(max_workers=2) as workers:
        assert list(workers.map(answer, ("fast", "reasoning"))) == ["fast", "reasoning"]


@pytest.mark.parametrize("fence", ["", "```", "```json"])
def test_first_json_object_in_commentary(fence):
    payload = {"text": 'a quoted "}" and {', "nested": [{"key": 1}]}
    reply = '<think>{"private":1}</think> Pretext {bad} <think>{"private":2}</think>\n'
    reply += fence + "\n" + json.dumps(payload) + "\n" + ("```" if fence else "") + ' trailing {"next":2}'
    assert a.extract_json_payload(reply) == payload
    with pytest.raises(ValueError):
        a.extract_json_payload('<think>{"private":1}</think> {bad}')


def test_literature_transport_retries_and_exhaustion(monkeypatch):
    for key in ("TAVILY_API_KEY", "S2_API_KEY"):
        monkeypatch.setenv(key, "mock")
    grounder = a.TavilyS2LiteratureGrounder(backoff=0, s2_min_interval=0)
    failures = iter([URLError("offline"), TimeoutError(), ConnectionResetError(), IncompleteRead(b"")])

    def request(url, headers, payload):
        if error := next(failures, None):
            raise error
        return dict(results=[]) if payload else dict(data=[])

    monkeypatch.setattr(a, "_request", request)
    assert grounder.search("query") == []
    failures = iter([TimeoutError()] * 5)
    with pytest.raises(RuntimeError, match="retries exhausted"):
        grounder.search("query")


@pytest.mark.parametrize(
    "predicate, description",
    [
        ("volume(-1)", "side chain volume"),
        ("polarity(-1)", "polarity"),
        ("turn(-1)", "beta turns"),
        ("aa(-1,1)", "residue identity"),
        ("grp(-1,2)", "amino acid groups"),
        ("pair(-1,1,-2,2)", "residue pairs"),
        ("same(-1,-2)", "repeats"),
        ("n_ramp(4)+c_ramp(4)+cdist", "protein termini"),
        ("pos+relpos", "relative position"),
        ("wvar(1,-4,-1)", "variance"),
        ("gini(-3,-1)", "Gini diversity"),
        ("nmask(-3,-1)", "masking"),
    ],
)
def test_biophysical_novelty_aliases(predicate, description):
    report = a.classify_circuit_novelty(predicate, [dict(title="Protein " + description)])
    assert report["category"] == "echoed_canonical"


def test_grounding_reports_only_validated_evidence(tmp_path):
    from scripts.mechanistic_physics import ground_validated_circuits as ground

    evidence = dict(
        predicate_src="volume(-1)",
        skill=0.91,
        fidelity_mean=0.75,
        p_holm=0.02,
        replicated_seeds=[1],
    )
    circuits = [dict(circuit_id="matched", validated=True, **evidence), dict(validated=False)]
    arm = dict(F_struct=dict(delta_L=0.001), megascale=dict(delta_rho=-0.1))
    receipt, output = tmp_path / "adjudication.json", tmp_path / "grounded.json"
    ground.write_json_with_sha256(
        receipt, dict(smoke=True, circuits=circuits, compiler=dict(arms=dict(ar=dict(matched=arm))))
    )
    ground.ground(receipt, output, smoke=True)
    (result,) = ground.study.read_receipt(output)["circuits"]
    assert evidence.items() <= result.items()
    assert result["compiled_delta_L_F_struct"] == 0.001 and result["compiled_delta_rho"] == -0.1
