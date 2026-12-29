"""Execute the SQL builder documentation examples and check navigation."""

import re
from pathlib import Path

from memframe.utils.plot_renderer import suppress_inline_display

ROOT = Path(__file__).resolve().parents[2]
DOC_PATH = ROOT / "docs" / "api" / "sql-builder.md"


def test_sql_builder_docs_examples_are_executable():
    text = DOC_PATH.read_text()
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert len(blocks) >= 10
    assert "mf.DataFrame(" in text
    assert 'filename="sql_builder_sales"' in text

    namespace = {"__name__": "__main__"}
    with suppress_inline_display():
        for index, block in enumerate(blocks):
            assert "assert " not in block.lower(), (
                "SQL builder docs examples must not use assertions"
            )
            try:
                exec(
                    compile(
                        block,
                        f"docs/api/sql-builder.md#block-{index}",
                        "exec",
                    ),
                    namespace,
                )
            except Exception as exc:
                first_line = next(
                    (line for line in block.splitlines() if line.strip()), ""
                )
                raise AssertionError(
                    f"SQL builder docs block {index} failed "
                    f"({first_line!r}): {exc}"
                ) from exc


def test_sql_builder_docs_are_linked():
    nav = (ROOT / "mkdocs.yml").read_text()
    assert "SQL Builder: api/sql-builder.md" in nav
    assert "sql-builder.md" in (ROOT / "docs" / "api" / "index.md").read_text()
    assert "docs/api/sql-builder.md" in (ROOT / "README.md").read_text()
