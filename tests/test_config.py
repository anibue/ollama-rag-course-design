import os
import importlib

import src.rag.config as config


def test_import_has_no_side_effect():
    # N16/A13-class guarantee: importing config never mutates the environment
    snap = dict(os.environ)
    importlib.reload(config)
    assert os.environ == snap


def test_setup_proxy_is_explicit():
    os.environ.pop("NO_PROXY", None)
    os.environ.pop("no_proxy", None)
    config.setup_proxy()
    assert os.environ.get("no_proxy") == config.OLLAMA_BASE_URL.split("//")[1]
