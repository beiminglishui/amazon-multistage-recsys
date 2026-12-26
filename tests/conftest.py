import json
from pathlib import Path

import pytest

from amazon_recsys.common import seed
from amazon_recsys.data import Data
from amazon_recsys.synthetic import generate


@pytest.fixture
def c():
    config = json.loads(Path("configs/demo.json").read_text())
    seed(config)
    return config


@pytest.fixture
def d(tmp_path, c):
    root = tmp_path / "data"
    generate(root)
    return Data(root, c)
