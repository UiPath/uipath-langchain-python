import os
import re
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from uipath_langchain._cli.cli_new import (
    UIPATH_LANGCHAIN_SCAFFOLD_MINOR,
    langgraph_new_middleware,
)

PIN_RE = re.compile(r'"uipath-langchain\[bedrock,vertex\]([^"]*)"')


class TestUipathLangchainScaffoldPin:
    """The scaffolded pin must admit the uipath-langchain release it ships with."""

    def test_scaffold_pin_admits_installed_version(self) -> None:
        """Guard: fails on every minor bump so the scaffold gets reviewed.

        When this fails, review the scaffold in ``cli_new.py`` (pin constant,
        ``main.py`` template, post-scaffold hints) for the new minor, then bump
        ``UIPATH_LANGCHAIN_SCAFFOLD_MINOR``.
        """
        installed = Version(version("uipath-langchain"))
        installed_minor = f"{installed.major}.{installed.minor}"
        assert UIPATH_LANGCHAIN_SCAFFOLD_MINOR == installed_minor, (
            f"uipath-langchain minor changed to {installed_minor} but "
            f"UIPATH_LANGCHAIN_SCAFFOLD_MINOR is {UIPATH_LANGCHAIN_SCAFFOLD_MINOR}; "
            f"review the scaffold in cli_new.py (pin, template, hints) and bump "
            f"the constant"
        )

    def test_scaffolded_pin_contains_installed_version(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression guard: runs against the real installed package, not a mock.

        A stale range would make ``uv sync`` downgrade the project's venv right
        after ``uipath new``.
        """
        monkeypatch.chdir(tmp_path)
        result = langgraph_new_middleware("demo")
        assert result.should_continue is False
        assert os.path.exists("main.py")
        assert os.path.exists("langgraph.json")
        content = (tmp_path / "pyproject.toml").read_text()
        match = PIN_RE.search(content)
        assert match is not None, content
        installed = version("uipath-langchain")
        assert SpecifierSet(match.group(1)).contains(installed, prereleases=True), (
            f"scaffolded pin '{match.group(1)}' does not contain installed "
            f"uipath-langchain {installed}"
        )


class TestNewDoesNotOverwrite:
    def test_existing_agent_is_left_untouched(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "main.py").write_text("# mine")
        (tmp_path / "pyproject.toml").write_text("# mine")

        result = langgraph_new_middleware("other-name")

        assert result.should_continue is False
        assert result.error_message is not None
        assert "'main.py'" in result.error_message
        assert "'langgraph.json'" not in result.error_message
        assert (tmp_path / "main.py").read_text() == "# mine"
        assert (tmp_path / "pyproject.toml").read_text() == "# mine"
        assert not (tmp_path / "langgraph.json").exists()

    def test_dangling_symlink_counts_as_existing(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        try:
            (tmp_path / "main.py").symlink_to(tmp_path / "missing.py")
        except OSError:
            pytest.skip("symlinks need privileges on this platform")

        result = langgraph_new_middleware("demo")

        assert result.error_message is not None
        assert "'main.py'" in result.error_message
        assert not (tmp_path / "missing.py").exists()

    def test_bare_pyproject_from_uv_init_is_replaced(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "pyproject.toml").write_text("# from uv init")

        result = langgraph_new_middleware("demo")

        assert result.should_continue is False
        assert result.error_message is None
        assert (tmp_path / "main.py").exists()
        assert 'name = "demo"' in (tmp_path / "pyproject.toml").read_text()


TEMPLATE_DIR = Path(__file__).parents[2] / "template"


class TestTemplatePin:
    """``template/`` must stay on the ``uipath new`` minor, or one minor behind.

    Studio Web builds its coded agent sample from ``template/``, which installs
    uipath-langchain from PyPI, so it can only move to a new minor once that minor
    is published. After a release, update the pin in ``template/pyproject.toml``
    and run ``uv lock`` in ``template/``.
    """

    def _template_pin(self) -> SpecifierSet:
        content = (TEMPLATE_DIR / "pyproject.toml").read_text()
        match = PIN_RE.search(content)
        assert match is not None, content
        return SpecifierSet(match.group(1))

    def _template_lock(self) -> Version:
        lock = tomllib.loads((TEMPLATE_DIR / "uv.lock").read_text())
        [locked] = [
            Version(package["version"])
            for package in lock["package"]
            if package["name"] == "uipath-langchain"
        ]
        return locked

    def test_template_lock_satisfies_template_pin(self) -> None:
        pin = self._template_pin()
        locked = self._template_lock()
        assert pin.contains(locked, prereleases=True), (
            f"template/uv.lock locks uipath-langchain {locked}, outside the "
            f"template/pyproject.toml pin '{pin}'; run uv lock in template/"
        )

    def test_template_lock_trails_scaffold_by_at_most_one_minor(self) -> None:
        locked = self._template_lock()
        major, minor = (
            int(part) for part in UIPATH_LANGCHAIN_SCAFFOLD_MINOR.split(".")
        )
        allowed = {(major, minor), (major, minor - 1)}
        assert (locked.major, locked.minor) in allowed, (
            f"template/uv.lock locks uipath-langchain {locked}, but uipath new "
            f"scaffolds {UIPATH_LANGCHAIN_SCAFFOLD_MINOR}.x; move template/ to "
            f"{UIPATH_LANGCHAIN_SCAFFOLD_MINOR} once it is on PyPI"
        )
