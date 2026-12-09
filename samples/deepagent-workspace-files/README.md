# DeepAgent workspace files

A [DeepAgents](https://github.com/langchain-ai/deepagents) agent that writes a report to a real file, suspends for a human review, and revises the same file after it resumes. In an Orchestrator job the file survives the suspend, even when the job resumes on another machine.

## Overview

`UiPathWorkspaceBackend` gives the agent's file tools (`write_file`, `read_file`, `edit_file`, `ls`, `glob`, `grep`) a folder on disk that belongs to the current run. When the job suspends, the UiPath CLI uploads that folder as job attachments. When the job resumes, it downloads them into a new folder before the agent continues.

Use it when the agent's files need to exist on disk. In this sample, the `request_review` tool opens `report.md` with plain Python, from `backend.cwd`, and sends its text to the reviewer. DeepAgents' default `StateBackend` keeps files inside the graph state instead, where your own tools can't open them.

## Requirements

- Python 3.11+
- A UiPath Automation Cloud tenant. The model runs through the UiPath LLM Gateway, so no model API key is needed.

## Installation

```bash
uv venv -p 3.11 .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv sync
uipath auth
```

## Usage

Run it as a job, so the files are kept:

```bash
uipath init
uipath pack
uipath publish
```

Start the process in Orchestrator with this input:

```json
{"messages": [{"type": "human", "content": "Write a short report on the benefits of unit tests"}]}
```

The job writes `/report.md`, calls `request_review` and suspends. To resume it, open the job in Orchestrator, expand **Resume conditions**, copy the **API** resume URL, and post the reviewer's feedback to it, for example `{"feedback": "Add a section on test speed"}`. See [Resuming with a plain value (API trigger)](../../docs/human_in_the_loop.md#resuming-with-a-plain-value-api-trigger). The agent then edits the same `/report.md` and replies with the final report.

You can also run it locally:

```bash
uipath run agent '{"messages": [{"type": "human", "content": "Write a short report on the benefits of unit tests"}]}'
uipath run agent '{"feedback": "Add a section on test speed"}' --resume
```

Outside a job each run gets a temporary folder, named in a warning and deleted when the runtime factory is disposed or the process exits. `uipath run --resume` starts a new process, so the draft is gone: `request_review` asks the agent to write it again and the run suspends for another review. In `uipath dev` the folder lasts for the whole session, so a resumed run still finds the draft. Only jobs keep the workspace across processes: the UiPath CLI turns it on only for Orchestrator jobs. `request_review` refuses to start a review without a draft. In a job the draft is restored before the tool runs again on resume, so the pending review picks up the reviewer's answer.

## How it works

1. The UiPath CLI sees that the LangGraph factory opts in to a managed workspace, and wraps each job run with it.
2. Before the run, the CLI restores the files recorded for this job into a new folder and makes it the run's workspace.
3. `UiPathWorkspaceBackend` looks up that folder on every file operation, so a graph built once at import time always uses the current run's folder.
4. When the run suspends, the CLI uploads the folder's changed files as job attachments and records them for the next run.

Your own tools can open the same folder through `backend.cwd`, or with `uipath.runtime.get_workspace_path()`, which raises outside a managed run.
