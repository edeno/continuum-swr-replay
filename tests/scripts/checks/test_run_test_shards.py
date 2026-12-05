"""The shard runner's split of the test files and its reading of the last
run's times."""

from __future__ import annotations

from scripts.checks import run_test_shards as shards


def test_every_file_goes_to_exactly_one_shard():
    weights = {f"tests/test_{i}.py": float(i % 7 + 1) for i in range(23)}
    split = shards.split_files(weights, 4)
    assert len(split) == 4
    placed = [f for shard in split for f in shard]
    assert sorted(placed) == sorted(weights)
    assert all(shard == sorted(shard) for shard in split)


def test_the_heaviest_files_go_to_different_shards_and_the_totals_balance():
    weights = {"a.py": 40.0, "b.py": 11.0, "c.py": 10.0, "d.py": 9.0, "e.py": 8.0}
    split = shards.split_files(weights, 2)
    assert split == [["a.py"], ["b.py", "c.py", "d.py", "e.py"]]
    split = shards.split_files({"a.py": 3.0, "b.py": 2.0, "c.py": 2.0, "d.py": 1.0}, 2)
    assert [
        sum({"a.py": 3, "b.py": 2, "c.py": 2, "d.py": 1}[f] for f in s) for s in split
    ] == [4, 4]


def test_more_shards_than_files_leaves_shards_empty():
    split = shards.split_files({"a.py": 1.0, "b.py": 1.0}, 3)
    assert split == [["a.py"], ["b.py"], []]


def test_the_last_runs_times_are_summed_by_file(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "shard_0.xml").write_text(
        "<testsuites><testsuite>"
        '<testcase classname="tests.test_x" name="t1" time="1.5"/>'
        '<testcase classname="tests.test_x.TestC" name="t2" time="2.0"/>'
        '<testcase classname="tests.test_gone" name="t3" time="9.0"/>'
        "</testsuite></testsuites>"
    )
    monkeypatch.chdir(tmp_path)
    assert shards.last_times(tmp_path / "logs") == {"tests/test_x.py": 3.5}
