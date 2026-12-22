import os

import numpy as np
import pytest

from ddm.models import MODELS, cache_dir, sha256_file


def _models_available() -> bool:
    for spec in MODELS.values():
        p = cache_dir() / spec.file
        if not p.is_file() or sha256_file(p) != spec.sha256:
            return False
    return True


requires_models = pytest.mark.skipif(
    not (_models_available() or os.environ.get("DDM_DOWNLOAD_MODELS") == "1"),
    reason="model files not cached (set DDM_DOWNLOAD_MODELS=1 to download them)",
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
