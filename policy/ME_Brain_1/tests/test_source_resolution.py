"""Check the policy source-link contract."""

import importlib.util
from pathlib import Path

import pytest


def load_script(name, relative):
    specification = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / relative)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_source_link_is_required_and_used(tmp_path, monkeypatch):
    module = load_script("focus_source", "_source.py")
    policy = tmp_path / "policy"
    policy.mkdir()
    monkeypatch.setattr(module, "__file__", str(policy / "_source.py"))
    monkeypatch.setattr(module.sys, "path", list(module.sys.path))
    with pytest.raises(FileNotFoundError, match="Missing source checkout link"):
        module.configure_source()
    repository = tmp_path / "source"
    (repository / "src/focus_vlwa").mkdir(parents=True)
    (policy / "focus-vlwa").symlink_to(repository, target_is_directory=True)
    assert module.configure_source() == repository
    assert str(repository / "src") in module.sys.path


def test_bundled_source_precedes_legacy_checkout(tmp_path, monkeypatch):
    from XPolicyLab.policy.ME_Brain_1 import _source
    import sys

    policy = tmp_path / "policy"
    bundled = policy / "source"
    legacy = policy / "focus-vlwa"
    (bundled / "src/focus_vlwa").mkdir(parents=True)
    (legacy / "src/focus_vlwa").mkdir(parents=True)
    monkeypatch.setattr(_source, "__file__", str(policy / "_source.py"))
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.delenv("FOCUS_VLWA_SOURCE", raising=False)
    assert _source.configure_source() == bundled
    assert sys.path[0] == str(bundled / "src")
