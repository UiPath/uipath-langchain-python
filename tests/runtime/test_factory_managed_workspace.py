from pathlib import Path

import pytest
from uipath.runtime import UiPathRuntimeContext

from uipath_langchain.runtime.factory import UiPathLangGraphRuntimeFactory


@pytest.fixture
def factory(tmp_path: Path) -> UiPathLangGraphRuntimeFactory:
    return UiPathLangGraphRuntimeFactory(
        UiPathRuntimeContext(
            runtime_dir=str(tmp_path),
            state_file=str(tmp_path / "state.db"),
        )
    )


async def test_factory_asks_the_host_for_a_managed_workspace(
    factory: UiPathLangGraphRuntimeFactory,
) -> None:
    settings = await factory.get_settings()

    assert settings is not None
    assert settings.managed_workspace is True
