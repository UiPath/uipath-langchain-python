import os
import shutil

import click
from uipath._cli._utils._console import ConsoleLogger
from uipath._cli.middlewares import MiddlewareResult

console = ConsoleLogger()

# The `uipath-langchain` minor release that scaffolded projects are pinned to.
# Deliberately a constant: the guard test in tests/cli/test_new.py fails on
# every minor bump so the scaffold (pin, template, hints) gets reviewed
# alongside the release rather than drifting silently.
UIPATH_LANGCHAIN_SCAFFOLD_MINOR = "0.21"


def generate_script(target_directory):
    template_script_path = os.path.join(
        os.path.dirname(__file__), "_templates/main.py.template"
    )
    target_path = os.path.join(target_directory, "main.py")

    shutil.copyfile(template_script_path, target_path)

    template_langgraph_json_path = os.path.join(
        os.path.dirname(__file__), "_templates/langgraph.json.template"
    )
    target_path = os.path.join(target_directory, "langgraph.json")
    shutil.copyfile(template_langgraph_json_path, target_path)


def generate_pyproject(target_directory, project_name):
    project_toml_path = os.path.join(target_directory, "pyproject.toml")
    major, minor = (int(part) for part in UIPATH_LANGCHAIN_SCAFFOLD_MINOR.split("."))
    toml_content = f"""[project]
name = "{project_name}"
version = "0.0.1"
description = "{project_name}"
authors = [{{ name = "John Doe", email = "john.doe@myemail.com" }}]
dependencies = [
    "uipath-langchain[bedrock,vertex]>={major}.{minor}.0, <{major}.{minor + 1}.0",
]
requires-python = ">=3.11"
"""

    with open(project_toml_path, "w") as f:
        f.write(toml_content)


def langgraph_new_middleware(name: str) -> MiddlewareResult:
    """Middleware to create demo langchain agent"""

    directory = os.getcwd()

    existing = [
        f
        for f in ("main.py", "langgraph.json", "pyproject.toml")
        if os.path.exists(os.path.join(directory, f))
    ]
    if existing:
        return MiddlewareResult(
            should_continue=False,
            error_message=(
                f"Refusing to overwrite existing {', '.join(repr(f) for f in existing)} "
                "in the current directory. Run `uipath new` in an empty folder."
            ),
        )

    try:
        with console.spinner(f"Creating new agent {name} in current directory ..."):
            generate_script(directory)
            console.success("Created 'main.py' file.")
            console.success("Created 'langgraph.json' file.")
            generate_pyproject(directory, name)
            console.success("Created 'pyproject.toml' file.")
            init_command = """uipath init"""
            run_command = """uipath run agent '{"topic": "UiPath"}'"""
            console.hint(
                f"""Initialize project: {click.style(init_command, fg="cyan")}"""
            )
            console.hint(f"""Run agent: {click.style(run_command, fg="cyan")}""")
        return MiddlewareResult(should_continue=False)
    except Exception as e:
        console.error(f"Error creating demo agent {str(e)}")
        return MiddlewareResult(
            should_continue=False,
            should_include_stacktrace=True,
        )
