"""The eval files of ``template/`` and ``samples/`` still load."""

from pathlib import Path

import pytest
from uipath.eval.helpers import EvalHelpers

ROOT = Path(__file__).parents[2]
EVAL_SETS = sorted(
    [
        *ROOT.glob("template/evaluations/eval-sets/*.json"),
        *ROOT.glob("samples/*/evaluations/eval-sets/*.json"),
    ]
)


def test_eval_sets_are_found() -> None:
    assert {path.relative_to(ROOT).parts[0] for path in EVAL_SETS} == {
        "samples",
        "template",
    }


@pytest.mark.parametrize("path", EVAL_SETS, ids=lambda p: str(p.relative_to(ROOT)))
async def test_eval_set_loads_with_its_evaluators(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # LLM judges read these when they are created; nothing is sent.
    monkeypatch.setenv("UIPATH_URL", "https://example.com/org/tenant")
    monkeypatch.setenv("UIPATH_ACCESS_TOKEN", "test")

    eval_set, _ = EvalHelpers.load_eval_set(str(path))
    evaluators = await EvalHelpers.load_evaluators(str(path), eval_set, "gpt-4o")

    assert eval_set.evaluations
    known = {evaluator.id for evaluator in evaluators}
    for item in eval_set.evaluations:
        assert set(item.evaluation_criterias) <= known, item.name
