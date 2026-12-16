"""Keep the runnable notebook cells in index-benefits.md working."""

import ast
import re
from pathlib import Path

DOC = Path("docs/api/index-benefits.md")


def _cells():
    text = DOC.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)\n```", text, flags=re.S)
    assert len(blocks) >= 8
    return blocks


def test_index_benefits_cells_parse_and_have_no_sql():
    for index, block in enumerate(_cells(), 1):
        ast.parse(block)
        assert "run_sql" not in block
        assert "SELECT " not in block.upper()


def test_index_benefits_duckdb_cells_run():
    namespace = {"__name__": "__main__"}
    for block in _cells():
        block = block.replace("ROWS = 200_000", "ROWS = 20_000")
        block = block.replace("RUNS = 5", "RUNS = 1")
        exec(compile(block, str(DOC), "exec"), namespace)

    assert namespace["BACKEND"] == "duckdb"
    assert namespace["created"] == ["idx_invoice_code"]
