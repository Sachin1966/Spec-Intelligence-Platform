from __future__ import annotations

import os
import tempfile
from pathlib import Path


def pytest_configure(config):
    """
    Configure isolated test DATA_DIR, DATABASE_URL, and offline LLM_PROVIDER
    BEFORE any app modules are imported, so tests never touch Volume D live data.
    """
    test_data_dir = Path(tempfile.mkdtemp(prefix="spec_intel_test_"))
    os.environ["DATA_DIR"] = str(test_data_dir)
    os.environ["DATABASE_URL"] = f"sqlite:///{(test_data_dir / 'test_spec_intel.db').as_posix()}"
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["EMBEDDING_MODEL"] = "hashing"
    os.environ["RERANKER_MODEL"] = "lexical"
