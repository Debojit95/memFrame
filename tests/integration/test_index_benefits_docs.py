"""Keep the runnable snippets in index-benefits.md working."""

import ast
import re
from pathlib import Path

DOC = Path("docs/api/index-benefits.md")


def _snippets():
    text = DOC.read_text(encoding="utf-8")
    return re.findall(r"```python\n(.*?)\n```", text, flags=re.S)


def test_index_benefits_snippets_parse_and_have_no_sql():
    blocks = _snippets()
    assert len(blocks) == 5
    for block in blocks:
        ast.parse(block)
        assert "run_sql" not in block
        assert "SELECT " not in block.upper()
        assert "pandas" not in block
        assert "numpy" not in block
        assert "pd." not in block
        assert "np." not in block
        assert "assert " not in block
        assert ".assign(" not in block
        assert " for " not in block
        assert "while " not in block


def test_index_benefits_duckdb_snippets_run():
    namespace = {"__name__": "__main__"}
    for block in _snippets():
        exec(compile(block, str(DOC), "exec"), namespace)

    assert namespace["BACKEND"] == "duckdb"
    assert "amount_sum" in str(namespace["summary"])
