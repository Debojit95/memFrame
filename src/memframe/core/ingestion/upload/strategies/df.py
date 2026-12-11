from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, Optional

import pyarrow as pa

from memframe.core.ingestion.upload.strategies.base import UploadStrategy
from memframe.exceptions import ConfigurationError


if TYPE_CHECKING:
    import pandas as pd


logger = logging.getLogger("memFrame")


class DfUploadStrategy(UploadStrategy):
    """Upload pipeline for user-supplied pandas DataFrames.

    Converts pandas to Arrow (pandas is used only because the caller supplied
    a DataFrame), then hands off to the shared Arrow upload pipeline.
    """

    async def upload(
        self,
        df: "pd.DataFrame",
        filename: Optional[str] = None,
        dtypes: Optional[Dict[str, str]] = None,
    ) -> str:
        await self._require_connection()
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "upload_df requires pandas. Please install pandas to use this method."
            ) from exc
        if not isinstance(df, pd.DataFrame):
            raise ConfigurationError("upload_df expects a pandas DataFrame.")
        if len(df.columns) == 0:
            raise ConfigurationError("DataFrame must have at least one column.")

        # Native Arrow inference first; fall back to an all-string table (whose
        # types are fixed by the heuristic detector after insert) if pandas
        # holds mixed-type columns Arrow cannot convert.
        try:
            arrow_table = pa.Table.from_pandas(df, preserve_index=False)
        except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError):
            logger.warning(
                "Native Arrow conversion failed; falling back to heuristic type detection"
            )
            arrow_table = pa.Table.from_pandas(df.astype(str), preserve_index=False)

        from memframe.core.ingestion.upload.strategies.arrow import ArrowUploadStrategy

        return await ArrowUploadStrategy(self._uploader).upload_table(
            arrow_table, filename, dtypes=dtypes
        )
