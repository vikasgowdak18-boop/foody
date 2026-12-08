"""Phase 0 environment smoke tests for ReviewIntel."""

import sys
from pathlib import Path


def test_python_version_311() -> None:
    """Verify the project runs on Python 3.11."""
    assert sys.version_info[:2] == (3, 11)


def test_core_dependencies_importable() -> None:
    """Verify all Phase 0 free libraries can be imported."""
    import chromadb  # noqa: F401
    import dotenv  # noqa: F401
    import groq  # noqa: F401
    import pandas  # noqa: F401
    import streamlit  # noqa: F401


def test_project_structure_exists() -> None:
    """Verify expected Phase 0 folders and config files exist."""
    root = Path(__file__).resolve().parent.parent
    expected_paths = [
        root / "src" / "ingestion",
        root / "src" / "rag",
        root / "tests",
        root / "chroma_db",
        root / "data" / "zomato.csv",
        root / "requirements.txt",
        root / ".gitignore",
        root / ".env.example",
    ]
    for path in expected_paths:
        assert path.exists(), f"Missing expected path: {path}"
