"""Local-first OSS mode: Hermes model for extraction, FastEmbed embeddings, on-disk Qdrant, no telemetry."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

FACT = "User drinks dark roast coffee every morning"


def test_package_import_turns_mem0_telemetry_off(plugin):
    import mem0.memory.telemetry as telemetry

    assert telemetry.MEM0_TELEMETRY is False


LOCAL_FLAGS = ["--mode", "oss", "--oss-llm", "hermes", "--oss-embedder", "fastembed"]


def test_local_flags_build_keyless_config(plugin, hermes_home):
    from mem0plugin._setup import build_oss_config, parse_flags

    oss_config, env_writes = build_oss_config(parse_flags(LOCAL_FLAGS))
    assert oss_config["llm"] == {"provider": "hermes", "config": {"model": "auto"}}
    assert oss_config["embedder"] == {"provider": "fastembed", "config": {"model": "BAAI/bge-small-en-v1.5", "embedding_dims": 384}}
    assert oss_config["vector_store"] == {"provider": "qdrant", "config": {"path": str(hermes_home / "mem0_qdrant")}}
    assert env_writes == {}


def test_hermes_llm_routes_through_aux_task_and_asks_for_json(plugin, hermes_home, fake_llm):
    from mem0plugin._hermes_llm import TASK_KEY, HermesAuxLLM

    fake_llm["llm_reply"] = '{"memory": []}'
    llm = HermesAuxLLM({"model": "auto"})
    out = llm.generate_response([{"role": "system", "content": "extract"}, {"role": "user", "content": "hi"}], response_format={"type": "json_object"})
    assert out == '{"memory": []}'
    call = fake_llm["llm_calls"][-1]
    assert call["task"] == TASK_KEY
    assert call["model"] is None  # "auto" leaves the choice to Hermes' task routing
    assert "JSON" in call["messages"][0]["content"]
    with pytest.raises(NotImplementedError):
        llm.generate_response([{"role": "user", "content": "x"}], tools=[{"type": "function"}])


def test_oss_backend_end_to_end_add_infer_then_search(plugin, hermes_home, fake_llm):
    """Real mem0 + real FastEmbed + real local Qdrant; only Hermes' call_llm is faked."""
    from mem0plugin._backend import OSSBackend
    from mem0plugin._hermes_llm import TASK_KEY
    from mem0plugin._setup import build_oss_config, parse_flags

    oss_config, _ = build_oss_config(parse_flags(LOCAL_FLAGS))
    fake_llm["llm_reply"] = json.dumps({"memory": [{"text": FACT}]})
    backend = OSSBackend(oss_config)
    try:
        backend.add([{"role": "user", "content": "I always start my day with a dark roast."}], user_id="u1", agent_id="hermes", infer=True)
        assert any(c["task"] == TASK_KEY for c in fake_llm["llm_calls"])
        hits = backend.search("what coffee does the user like?", filters={"user_id": "u1"}, top_k=3)
        assert hits and hits[0]["memory"] == FACT
        assert backend.search("coffee", filters={"user_id": "someone-else"}, top_k=3) == []
    finally:
        backend.close()
    # Everything stays inside the profile home.
    assert (hermes_home / "mem0_qdrant").is_dir()
    assert any((hermes_home / "mem0_fastembed").iterdir())

def test_profiles_do_not_share_chat_history(plugin, hermes_home, fake_llm):
    """mem0 replays recent raw messages into extraction, so its history DB must be per profile."""
    from mem0plugin._backend import shared_oss_backend
    from mem0plugin._setup import build_oss_config, parse_flags

    fake_llm["llm_reply"] = json.dumps({"memory": []})
    backends = []
    try:
        for name, text in (("a", "SECRET-OF-PROFILE-A"), ("b", "hello from b")):
            home = hermes_home / name
            home.mkdir()
            fake_llm["home"] = str(home)
            backends.append(shared_oss_backend(build_oss_config(parse_flags(LOCAL_FLAGS))[0]))
            backends[-1].add([{"role": "user", "content": text}], user_id="same-user", agent_id="hermes", infer=True)
        assert "SECRET-OF-PROFILE-A" not in json.dumps(fake_llm["llm_calls"][-1]["messages"])
        assert all((hermes_home / name / "mem0_history.db").is_file() for name in ("a", "b"))
    finally:
        for backend in backends:
            backend.close()


def test_sessions_in_one_process_share_the_local_store(plugin, hermes_home, fake_llm):
    """Local Qdrant allows one client per folder, and the gateway runs every session in one process."""
    from mem0plugin._backend import shared_oss_backend
    from mem0plugin._setup import build_oss_config, parse_flags

    oss_config, _ = build_oss_config(parse_flags(LOCAL_FLAGS))
    first, second = shared_oss_backend(oss_config), shared_oss_backend(oss_config)
    try:
        first.add([{"role": "user", "content": FACT}], user_id="u2", agent_id="hermes", infer=False)
        first.close()  # one session ends; the other keeps working
        assert second.search("coffee", filters={"user_id": "u2"}, top_k=1)[0]["memory"] == FACT
    finally:
        second.close()
    third = shared_oss_backend(oss_config)  # reopens cleanly after the last close
    try:
        assert third.search("coffee", filters={"user_id": "u2"}, top_k=1)[0]["memory"] == FACT
    finally:
        third.close()


_HERMES_LOAD_ORDER = """
import importlib.util, pathlib, sys
sys.path.insert(0, sys.argv[1] + "/tests")
import conftest
repo = pathlib.Path(sys.argv[1])
pkg_spec = importlib.util.spec_from_file_location("p", repo / "__init__.py", submodule_search_locations=[str(repo)])
sys.modules["p"] = importlib.util.module_from_spec(pkg_spec)
sub = sys.argv[2]
spec = importlib.util.spec_from_file_location("p." + sub, repo / (sub + ".py"))
mod = sys.modules["p." + sub] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
import mem0.memory.telemetry as t
print("telemetry", t.MEM0_TELEMETRY)
"""


@pytest.mark.parametrize("submodule", ["_hermes_llm", "_openai_llm"])
def test_telemetry_is_off_when_hermes_loads_submodules_first(submodule):
    """Hermes' plugin loader executes sibling modules before the package's __init__.py."""
    env = {k: v for k, v in os.environ.items() if k != "MEM0_TELEMETRY"}
    repo = str(Path(__file__).resolve().parents[1])
    out = subprocess.run([sys.executable, "-c", _HERMES_LOAD_ORDER, repo, submodule], env=env, capture_output=True, text=True)
    assert out.stdout.strip().endswith("telemetry False"), out.stdout + out.stderr[-1500:]


def test_save_in_progress_survives_session_close(plugin, hermes_home, fake_llm, monkeypatch):
    """shutdown() stops waiting after 5 s, so a slow extraction can outlive its session."""
    from mem0plugin._backend import shared_oss_backend
    from mem0plugin._setup import build_oss_config, parse_flags

    oss_config, _ = build_oss_config(parse_flags(LOCAL_FLAGS))
    aux = sys.modules["agent.auxiliary_client"]
    fast_llm, started, finish = aux.call_llm, threading.Event(), threading.Event()

    def slow_llm(*args, **kwargs):
        started.set()
        assert finish.wait(60)
        return fast_llm(*args, **kwargs)

    monkeypatch.setattr(aux, "call_llm", slow_llm)
    fake_llm["llm_reply"] = json.dumps({"memory": [{"text": FACT}]})
    session, errors = shared_oss_backend(oss_config), []

    def save():
        try:
            session.add([{"role": "user", "content": "I start my day with a dark roast."}], user_id="u3", agent_id="hermes", infer=True)
        except Exception as exc:
            errors.append(exc)

    saver = threading.Thread(target=save)
    saver.start()
    assert started.wait(60)
    session.close()
    finish.set()
    saver.join(60)
    assert errors == []
    after = shared_oss_backend(oss_config)
    try:
        assert [m["memory"] for m in after.search("coffee", filters={"user_id": "u3"}, top_k=3)] == [FACT]
    finally:
        after.close()


_OTHER_PROCESS = """
import json, sys, time
sys.path.insert(0, sys.argv[1] + "/tests")
import conftest
conftest._state["home"] = sys.argv[2]
conftest._load_package()
from mem0plugin._backend import OSSBackend
backend = OSSBackend(json.loads(sys.argv[3]))
print("open", flush=True)
time.sleep(float(sys.argv[4]))
backend.add([{"role": "user", "content": sys.argv[5]}], user_id="u4", agent_id="hermes", infer=False)
backend.close()
"""


def test_other_processes_can_use_the_store_while_a_session_is_open(plugin, hermes_home, fake_llm):
    """Embedded Qdrant allows one process at a time; scheduled jobs can start a second Hermes process."""
    from mem0plugin._backend import shared_oss_backend
    from mem0plugin._setup import build_oss_config, parse_flags

    oss_config, _ = build_oss_config(parse_flags(LOCAL_FLAGS))
    session = shared_oss_backend(oss_config)
    try:
        assert session.search("coffee", filters={"user_id": "u4"}, top_k=3) == []
        other = subprocess.Popen([sys.executable, "-c", _OTHER_PROCESS, str(Path(__file__).resolve().parents[1]), str(hermes_home), json.dumps(oss_config), "2", FACT],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        first_line = other.stdout.readline().strip()
        # The other process holds the store right now: this call must wait for it, not fail.
        found = [m["memory"] for m in session.search("coffee", filters={"user_id": "u4"}, top_k=3)] if first_line == "open" else None
        _, stderr = other.communicate(timeout=60)
        assert first_line == "open" and other.returncode == 0, stderr[-800:]
        assert found == [FACT]
    finally:
        session.close()
