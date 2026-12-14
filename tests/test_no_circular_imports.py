"""Test that every module of uipath_langchain imports on its own.

Each module is imported as the first uipath_langchain module of the process,
so circular imports that module caching would hide show up.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

PACKAGE = "uipath_langchain"

EXCLUDED = {
    "uipath_langchain.chat.bedrock",
    "uipath_langchain.chat.vertex",
}

IMPORT_EACH_MODULE = """
import importlib, json, sys, traceback

failures = {}
for name in sys.argv[1:]:
    for key in [k for k in sys.modules if k.split(".")[0] == "uipath_langchain"]:
        del sys.modules[key]
    try:
        importlib.import_module(name)
    except BaseException:
        failures[name] = traceback.format_exc()
print(json.dumps(failures))
"""


def _all_modules() -> list[str]:
    spec = importlib.util.find_spec(PACKAGE)
    assert spec is not None and spec.origin is not None
    root = Path(spec.origin).parent.parent
    modules = []
    for path in sorted((root / PACKAGE).rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        modules.append(".".join(parts))
    return [m for m in modules if m not in EXCLUDED]


def test_each_module_imports_first_without_circular_imports() -> None:
    modules = _all_modules()
    chunk_count = min(os.cpu_count() or 1, 8)
    chunks = [modules[i::chunk_count] for i in range(chunk_count)]
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", IMPORT_EACH_MODULE, *chunk],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for chunk in chunks
    ]

    failures: dict[str, str] = {}
    for process in processes:
        stdout, stderr = process.communicate()
        assert process.returncode == 0, stderr
        failures.update(json.loads(stdout.splitlines()[-1]))

    assert not failures, "\n\n".join(f"{m}:\n{tb}" for m, tb in failures.items())
