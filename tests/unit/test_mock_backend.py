"""Property 6: Determinism under fixed seed.

For any seed s and any prompt list, two ``MockBackend(seed=s).generate(...)``
calls return byte-identical outputs.
"""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings, strategies as st

from tools.inference.backend import MockBackend, from_config


@given(
    seed=st.integers(min_value=0, max_value=10**6),
    prompts=st.lists(st.text(min_size=1, max_size=200),
                     min_size=1, max_size=20),
)
@settings(max_examples=80, deadline=None,
          suppress_health_check=[HealthCheck.too_slow])
def test_mock_backend_is_deterministic(seed, prompts):
    a = MockBackend(seed=seed).generate(prompts)
    b = MockBackend(seed=seed).generate(prompts)
    assert a == b


def test_mock_backend_personality_returns_3():
    out = MockBackend(seed=1).generate([
        "On a scale of 1 to 5, how strongly do you agree?"
    ])
    assert out == ["3"]


def test_mock_backend_capability_returns_letter():
    out = MockBackend(seed=1).generate([
        "Question: what is X?\nA. foo\nB. bar\nC. baz\nD. qux"
    ])
    assert out[0] in {"A", "B", "C", "D"}


def test_factory_returns_mock_under_smoke(monkeypatch):
    monkeypatch.setenv("POGP_SMOKE", "1")
    backend = from_config({"method": "sft", "seed": 7,
                            "llamafactory": {"model_name_or_path": "x",
                                              "output_dir": "y"}})
    assert isinstance(backend, MockBackend)
