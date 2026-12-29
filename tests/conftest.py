import re

import pytest
from pytest_httpx import HTTPXMock


@pytest.fixture
def empty_llm_discovery(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(
        url=re.compile(r".*/llm/api/capabilities"),
        status_code=404,
        is_optional=True,
        is_reusable=True,
    )
    httpx_mock.add_response(
        url=re.compile(r".*/llm/api/discovery.*"),
        json=[],
        is_optional=True,
        is_reusable=True,
    )
