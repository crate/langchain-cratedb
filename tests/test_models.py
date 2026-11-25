import os
import re
from pathlib import Path

import openai
import pytest

ROOT = Path(__file__).parent.parent
SOURCES = [*(ROOT / "examples").rglob("*.py"), *(ROOT / "docs").rglob("*.ipynb")]
MODEL_NAME = re.compile(r"\b(?:gpt|text-embedding)-[\w.-]*\w")


def model_names() -> list[str]:
    return sorted(
        {name for path in SOURCES for name in MODEL_NAME.findall(path.read_text())}
    )


@pytest.mark.parametrize("name", model_names())
def test_openai_model_exists(name: str) -> None:
    """
    Every OpenAI model named by an example program or a notebook is offered.

    Only a "model not found" answer fails. Any other failure to reach OpenAI skips.
    """
    if "OPENAI_API_KEY" not in os.environ:
        pytest.skip("Skipping test because `OPENAI_API_KEY` is not defined")
    try:
        openai.OpenAI().models.retrieve(name)
    except openai.NotFoundError:
        raise
    except openai.OpenAIError as ex:
        pytest.skip(f"Skipping test because OpenAI did not answer: {ex}")
