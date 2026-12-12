"""Visit counter tests never use real Upstash credentials or external calls."""
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import pytest

from ocean_ai.visitors import (
    CounterError, LocalCounter, UpstashCounter, count_new_session, create_counter,
)


def test_new_sessions_increment_while_reruns_do_not(tmp_path):
    c = LocalCounter(tmp_path / "visits.json")
    alice, bob = {}, {}
    assert count_new_session(c, alice).total == 1
    assert count_new_session(c, alice).total == 1
    assert count_new_session(c, bob).total == 2
    assert count_new_session(c, alice).total == 2
    assert c.read() == 2
    assert json.loads((tmp_path / "visits.json").read_text())["visits"] == 2


def test_local_counter_survives_backend_reconstruction(tmp_path):
    file = tmp_path / "visits.json"
    LocalCounter(file).increment()
    assert LocalCounter(file).read() == 1
    assert LocalCounter(file).increment() == 2


def test_threaded_increments_are_not_lost(tmp_path):
    c = LocalCounter(tmp_path / "visits.json")
    with ThreadPoolExecutor(max_workers=12) as pool:
        values = list(pool.map(lambda _: c.increment(), range(30)))
    assert len(set(values)) == 30
    assert c.read() == 30


def test_no_fabricated_reset_for_corrupt_file(tmp_path):
    filename = tmp_path / "visits.json"
    filename.write_text("{broken")
    with pytest.raises(CounterError):
        LocalCounter(filename).read()
    state = {}
    assert count_new_session(LocalCounter(filename), state).total is None


def test_upstash_atomic_rest_commands():
    c = UpstashCounter("https://sample.upstash.io", "fake-test-token", "my-visits")
    with patch("ocean_ai.visitors.requests.post") as post:
        response = Mock(status_code=200)
        response.json.return_value = {"result": 9}
        post.return_value = response
        assert c.increment() == 9
        args = post.call_args.kwargs
        assert args["json"] == ["INCR", "my-visits"]
        assert args["headers"]["Authorization"] == "Bearer fake-test-token"
        response.json.return_value = {"result": "9"}
        assert c.read() == 9
        assert post.call_args.kwargs["json"] == ["GET", "my-visits"]


def test_remote_failure_never_replaces_cloud_total_with_local(tmp_path):
    from requests.exceptions import Timeout
    backend = UpstashCounter("https://sample.upstash.io", "fake", "count")
    with patch("ocean_ai.visitors.requests.post", side_effect=Timeout):
        state = {}
        outcome = count_new_session(backend, state)
        assert outcome.total is None
        assert not state.get("_ocean_visitor_recorded")
        assert not (tmp_path / "visits.json").exists()


def test_counter_configuration(tmp_path, monkeypatch):
    for key in ("UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN", "VISITOR_COUNTER_KEY"):
        monkeypatch.delenv(key, raising=False)
    assert isinstance(create_counter({}, tmp_path / "visits.json"), LocalCounter)
    assert isinstance(create_counter({"UPSTASH_REDIS_REST_URL": "https://sample.upstash.io",
                                      "UPSTASH_REDIS_REST_TOKEN": "token"}), UpstashCounter)
    with pytest.raises(CounterError):
        create_counter({"UPSTASH_REDIS_REST_URL": "https://sample.upstash.io"})
    with pytest.raises(ValueError):
        create_counter({"UPSTASH_REDIS_REST_URL": "http://insecure.test",
                        "UPSTASH_REDIS_REST_TOKEN": "token"})
