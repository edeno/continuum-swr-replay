"""The loader of the model series' stored objects (``runs/stored_objects.py``):
a class whose instances are stored can move to another module when the move
is entered in ``MOVED`` (one class) or ``MOVED_MODULES`` (a whole module)."""

from __future__ import annotations

import importlib
import pickle
import sys
import textwrap

import pandas as pd
import pytest

from continuum_swr_replay.runs import stored_objects

CLASS_SOURCE = textwrap.dedent(
    """
    from dataclasses import dataclass

    @dataclass
    class Thing:
        value: int
    """
)

#: The temporary package and its modules, dropped from ``sys.modules`` so that
#: each test imports its own.
PACKAGE_MODULES = ("pkg", "pkg.oldplace", "pkg.newplace", "pkg.third")


@pytest.fixture
def moved_class(tmp_path, monkeypatch):
    """Pickle bytes of an object and of a frame holding one, written while the
    class ``Thing`` lived in ``oldplace``; then the class moves to
    ``newplace`` and ``oldplace`` is gone. Returns the pickles' paths."""
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "oldplace.py").write_text(CLASS_SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in PACKAGE_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    from pkg import oldplace  # type: ignore[import-not-found]

    thing = oldplace.Thing(3)
    frame = pd.DataFrame({"a": [1, 2], "held": [thing, oldplace.Thing(4)]})
    frame.attrs["stored"] = oldplace.Thing(5)
    thing_path = tmp_path / "thing.pkl"
    with open(thing_path, "wb") as handle:
        pickle.dump({"format": 1}, handle)
        pickle.dump(thing, handle)
    frame_path = tmp_path / "frame.pkl"
    frame.to_pickle(frame_path)

    (package / "oldplace.py").unlink()
    (package / "newplace.py").write_text(CLASS_SOURCE)
    monkeypatch.delitem(sys.modules, "pkg.oldplace")
    importlib.invalidate_caches()
    monkeypatch.setattr(stored_objects, "MOVED", {})
    monkeypatch.setattr(stored_objects, "MOVED_MODULES", {})
    return thing_path, frame_path


def _check_frame(frame: pd.DataFrame) -> None:
    from pkg.newplace import Thing  # type: ignore[import-not-found]

    assert frame["held"].tolist() == [Thing(3), Thing(4)]
    assert frame.attrs == {"stored": Thing(5)}


def test_a_moved_class_does_not_load_without_an_entry(moved_class):
    thing_path, frame_path = moved_class
    for path in (thing_path, frame_path):
        with pytest.raises(stored_objects.StoredClassError) as error:
            if path == thing_path:
                with open(path, "rb") as handle:
                    stored_objects.load(handle)
                    stored_objects.load(handle)
            else:
                stored_objects.load(path)
        message = str(error.value)
        assert str(path) in message
        assert "pkg.oldplace.Thing" in message
        assert "MOVED" in message


def test_a_class_entry_loads_it(moved_class):
    thing_path, frame_path = moved_class
    stored_objects.MOVED[("pkg.oldplace", "Thing")] = ("pkg.newplace", "Thing")
    with open(thing_path, "rb") as handle:
        assert stored_objects.load(handle) == {"format": 1}
        thing = stored_objects.load(handle)
    from pkg.newplace import Thing  # type: ignore[import-not-found]

    assert thing == Thing(3)
    assert type(thing) is Thing
    _check_frame(stored_objects.load(frame_path))


def test_a_class_entry_may_rename_it(moved_class, tmp_path):
    thing_path, _ = moved_class
    (tmp_path / "pkg" / "newplace.py").write_text(
        CLASS_SOURCE.replace("class Thing", "class Renamed")
    )
    importlib.invalidate_caches()
    stored_objects.MOVED[("pkg.oldplace", "Thing")] = ("pkg.newplace", "Renamed")
    with open(thing_path, "rb") as handle:
        stored_objects.load(handle)
        thing = stored_objects.load(handle)
    assert type(thing).__name__ == "Renamed"
    assert thing.value == 3


def test_a_module_entry_loads_it(moved_class):
    thing_path, frame_path = moved_class
    stored_objects.MOVED_MODULES["pkg.oldplace"] = "pkg.newplace"
    with open(thing_path, "rb") as handle:
        stored_objects.load(handle)
        thing = stored_objects.load(handle)
    from pkg.newplace import Thing  # type: ignore[import-not-found]

    assert thing == Thing(3)
    _check_frame(stored_objects.load(frame_path))


def test_a_class_entry_comes_before_a_module_entry(moved_class, tmp_path):
    thing_path, _ = moved_class
    (tmp_path / "pkg" / "third.py").write_text(CLASS_SOURCE)
    importlib.invalidate_caches()
    stored_objects.MOVED_MODULES["pkg.oldplace"] = "pkg.newplace"
    stored_objects.MOVED[("pkg.oldplace", "Thing")] = ("pkg.third", "Thing")
    with open(thing_path, "rb") as handle:
        stored_objects.load(handle)
        thing = stored_objects.load(handle)
    assert type(thing).__module__ == "pkg.third"


def test_a_frame_loads_as_pandas_loads_it(tmp_path):
    frame = pd.DataFrame(
        {"x": [1.0, float("nan")], "t": pd.to_datetime(["2020-01-01", None])},
        index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2)]),
    ).astype({"x": "float32"})
    frame["c"] = pd.Categorical(["u", "v"])
    frame.attrs["note"] = {"k": [1, 2]}
    path = tmp_path / "frame.pkl"
    frame.to_pickle(path)
    loaded = stored_objects.load(path)
    expected = pd.read_pickle(path)
    pd.testing.assert_frame_equal(loaded, expected)
    assert loaded.attrs == expected.attrs


def test_the_scan_lists_the_package_addresses_without_loading(tmp_path):
    """Both pickles of a file are read, by the protocol-2 ``GLOBAL`` and by the
    protocol-4+ ``STACK_GLOBAL`` with its memoized strings; addresses outside
    the package are left out."""
    from continuum_swr_replay.analysis.regression.record import FitRecord, NoFit
    from continuum_swr_replay.analysis.regression.terms import Category, Smooth

    path = tmp_path / "two.pkl"
    with open(path, "wb") as handle:
        pickle.dump([FitRecord, Category], handle, protocol=2)
        pickle.dump(
            [Smooth, Smooth, NoFit, pd.DataFrame({"a": [1]})],
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    record = "continuum_swr_replay.analysis.regression.record"
    terms = "continuum_swr_replay.analysis.regression.terms"
    assert stored_objects.package_addresses(path) == {
        (record, "FitRecord"),
        (record, "NoFit"),
        (terms, "Category"),
        (terms, "Smooth"),
    }


def test_a_stored_address_is_the_inverse_of_a_class_entry(monkeypatch):
    """An object that moved is known to the stored files by its old address; an
    object that did not move by its own."""
    monkeypatch.setattr(
        stored_objects, "MOVED", {("pkg.oldplace", "Thing"): ("pkg.newplace", "Thing")}
    )
    assert stored_objects.stored_address("pkg.newplace", "Thing") == (
        "pkg.oldplace",
        "Thing",
    )
    assert stored_objects.stored_address("pkg.newplace", "Other") == (
        "pkg.newplace",
        "Other",
    )


def test_a_stored_address_follows_a_chain_to_the_oldest(monkeypatch):
    monkeypatch.setattr(
        stored_objects,
        "MOVED",
        {
            ("pkg.first", "Thing"): ("pkg.second", "Thing"),
            ("pkg.second", "Thing"): ("pkg.third", "Renamed"),
        },
    )
    assert stored_objects.stored_address("pkg.third", "Renamed") == (
        "pkg.first",
        "Thing",
    )


def test_a_stored_address_refuses_two_old_addresses_of_one_new(monkeypatch):
    """The inverse would be ambiguous."""
    monkeypatch.setattr(
        stored_objects,
        "MOVED",
        {
            ("pkg.a", "Thing"): ("pkg.new", "Thing"),
            ("pkg.b", "Thing"): ("pkg.new", "Thing"),
        },
    )
    with pytest.raises(ValueError, match="pkg.new.Thing"):
        stored_objects.stored_address("pkg.other", "Name")


def test_the_committed_table_has_an_inverse():
    for new in stored_objects.MOVED.values():
        old = stored_objects.stored_address(*new)
        assert stored_objects.resolve(*old) == new
