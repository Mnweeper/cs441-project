import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def metadata_zip(repo_root: Path) -> Path:
    path = repo_root / "data" / "metadata" / "fma_metadata.zip"
    if not path.exists():
        pytest.skip("FMA metadata not downloaded; see README 'Data'")
    return path


@pytest.fixture(scope="session")
def pool_csv(repo_root: Path) -> Path:
    path = repo_root / "data" / "processed" / "pool.csv"
    if not path.exists():
        pytest.skip("pool.csv missing; run `python -m src.data.metadata`")
    return path
