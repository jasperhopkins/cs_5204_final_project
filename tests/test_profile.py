import multiprocessing

import pytest

from regal.classify.profile import (
    MIN_N,
    Profiles,
    ProfileStore,
    command_key,
    profile_key,
    refine,
)
from regal.classify.rules import predict_llm, predict_tool
from regal.events import Regime


@pytest.mark.parametrize(
    ("command", "key"),
    [
        ("ls -la", "ls"),
        ("cd /work && python -m unittest -v", "python -m unittest"),
        ("cd /work\npython3.12 test_primes.py", "python test_primes.py"),
        ("python -c 'print(1)'", "python -c"),
        ("FOO=1 timeout 30 pytest -x", "pytest"),
        ("sudo -E make -j4", "make"),
        ("bash -lc 'cd /w; make'", "make"),
        ("nl -ba primes.py | sed -n '1,5p'", "nl+sed"),
        ("sed -i 's/a/b/' x.py && python -m unittest", "sed+python -m unittest"),
        ("echo a; echo b", "echo"),
        ("cd /tmp", "cd"),
        ("", "?"),
        # Heredoc bodies are data: quotes and keywords inside them are ignored.
        ("cat <<'EOF' > f.py\nx = \"it's\"\nimport os\nEOF", "cat"),
        ("cat <<EOF > a\nhi\nEOF\npytest -q", "cat+pytest"),
        ("echo 'unbalanced", "echo"),
    ],
)
def test_command_key(command, key):
    assert command_key(command) == key


def test_profile_key_shapes():
    assert profile_key("bash", {"command": "pytest -q", "cwd": "/w"}) == "bash:pytest"
    assert profile_key("search", {"q": "x", "k": 5}) == "search:k,q:0"
    assert profile_key("search", {"q": "x" * 1000}) == "search:q:4"
    assert profile_key("noargs", None) == "noargs"


def test_profiles_need_min_n_then_follow_majority():
    p = Profiles()
    assert p.predict("bash:pytest", "bash") is None
    p.update("bash:pytest", "bash", Regime.CPU_TOOL, 1000.0, 0.9)
    cold = p.predict("bash:pytest", "bash")
    assert cold.regime == Regime.UNKNOWN and cold.est_duration_ms == 1000.0
    for _ in range(MIN_N):
        p.update("bash:pytest", "bash", Regime.CPU_TOOL, 2000.0, 0.8)
    warm = p.predict("bash:pytest", "bash")
    assert (warm.regime, warm.source) == (Regime.CPU_TOOL, "C")
    assert 1000.0 < warm.est_duration_ms < 2000.0  # EWMA
    assert 0.5 < warm.confidence < 1.0
    # An unseen key of a known tool still gets the tool-level duration estimate.
    other = p.predict("bash:ls", "bash")
    assert other.regime == Regime.UNKNOWN and other.est_duration_ms is not None
    # The decayed votes follow a change in behavior.
    for _ in range(5):
        p.update("bash:pytest", "bash", Regime.IO_TOOL, 50.0, 0.05)
    assert p.predict("bash:pytest", "bash").regime == Regime.IO_TOOL


def test_unknown_observations_are_ignored():
    p = Profiles()
    p.update("k", "t", Regime.UNKNOWN, 10.0)
    assert p.predict("k", "t") is None


def test_refine_tiers():
    profile = Profiles()
    for _ in range(3):
        profile.update("bash:pytest", "bash", Regime.CPU_TOOL, 500.0)
        profile.update("llm:m", "llm", Regime.GPU_INFER, 900.0)
    # C overrides A's UNKNOWN for tools...
    tool = refine(predict_tool("bash", {}), profile.predict("bash:pytest", "bash"))
    assert (tool.regime, tool.source) == (Regime.CPU_TOOL, "C")
    # ...but an LLM keeps A's call-type label and only borrows C's duration.
    llm = refine(predict_llm("local"), profile.predict("llm:m", "llm"))
    assert (llm.regime, llm.source, llm.est_duration_ms) == (Regime.GPU_INFER, "A", 900.0)
    # No history: A unchanged.
    assert refine(predict_tool("x", {}), None).regime == Regime.UNKNOWN


def _writer(path, regime, n):
    store = ProfileStore(path)
    for i in range(n):
        store.record("bash:job", "bash", Regime(regime), float(i))


def test_store_is_shared_between_processes(tmp_path):
    path = tmp_path / "profile.jsonl"
    reader = ProfileStore(path)
    procs = [
        multiprocessing.Process(target=_writer, args=(path, r, 50)) for r in ("CPU_TOOL", "IO_TOOL")
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    reader.refresh()
    assert reader.profiles.stats["bash:job"].n == 100  # no lost or torn lines
    # Replaying the same log gives an identical profile in a fresh process.
    fresh = ProfileStore(path)
    a, b = reader.profiles.stats["bash:job"], fresh.profiles.stats["bash:job"]
    assert (a.n, a.duration_ms, a.votes) == (b.n, b.duration_ms, b.votes)


def test_store_skips_partial_last_line(tmp_path):
    path = tmp_path / "profile.jsonl"
    store = ProfileStore(path)
    store.record("k", "t", Regime.CPU_TOOL, 1.0)
    with path.open("a") as f:
        f.write('{"key":"k","name":"t","regime":"CPU_TOOL","ms":2')  # writer mid-line
    store.refresh()
    assert store.profiles.stats["k"].n == 1
    with path.open("a") as f:
        f.write(".0}\n")
    store.refresh()
    assert store.profiles.stats["k"].n == 2


def test_in_memory_store():
    store = ProfileStore()
    for _ in range(MIN_N):
        store.record("k", "t", Regime.IO_TOOL, 5.0)
    assert store.predict("k", "t").regime == Regime.IO_TOOL
