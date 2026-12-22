"""Execute every Python example in the chaining documentation page."""

import re
from pathlib import Path

from memframe.utils.plot_renderer import suppress_inline_display

DOC_PATH = Path(__file__).resolve().parents[2] / "docs" / "api" / "chaining.md"


def test_chaining_docs_examples_are_executable():
    text = DOC_PATH.read_text()
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert len(blocks) >= 40, "chaining docs should contain many runnable examples"

    namespace = {"__name__": "__main__"}
    with suppress_inline_display():
        for index, block in enumerate(blocks):
            assert "assert" not in block.lower(), (
                "chaining docs examples must not use assertions"
            )
            assert "AssertionError" not in block
            assert ".assign(" not in block and "assign(" not in block, (
                "chaining docs examples must call operations by API name"
            )
            assert "analytix.filter import F" not in block
            assert "F." not in block, "chaining docs must use expression filters only"
            try:
                exec(
                    compile(block, f"docs/api/chaining.md#block-{index}", "exec"),
                    namespace,
                )
            except Exception as exc:
                first_line = next(
                    (line for line in block.splitlines() if line.strip()), ""
                )
                raise AssertionError(
                    f"chaining docs block {index} failed ({first_line!r}): {exc}"
                ) from exc

    mf = namespace.get("mf")
    if mf is not None and getattr(mf, "_backend", None) is not None:
        mf.close()
