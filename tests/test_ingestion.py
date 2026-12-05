from pathlib import Path

from src.rag import ingestion
from tests.fakes import MockEmbedder


def _make_data(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "alpha.md").write_text(
        "操作系统是管理计算机硬件与软件资源的系统程序，负责进程调度与内存管理。", encoding="utf-8"
    )
    (data_dir / "beta.md").write_text(
        "Database systems store and query structured records.", encoding="utf-8"
    )
    return data_dir


def test_node_ids_deterministic_and_source_metadata(tmp_path):
    data_dir = _make_data(tmp_path)
    idx = ingestion.build_index(str(data_dir), MockEmbedder(), str(tmp_path / "store"), "test_kb")
    nodes = list(idx.docstore.docs.values())
    assert len(nodes) > 0
    # amendment #4: the filename->node_ids mapping layer depends on id_ stem + source
    assert all(n.id_.split("::")[0] in ("alpha", "beta") for n in nodes)
    assert all(n.metadata["source"].endswith(".md") for n in nodes)


def test_reload_roundtrip(tmp_path):
    data_dir = _make_data(tmp_path)
    ingestion.build_index(str(data_dir), MockEmbedder(), str(tmp_path / "store"), "test_kb")
    idx2 = ingestion.load_index(str(tmp_path / "store"), "test_kb", MockEmbedder())
    assert len(idx2.docstore.docs) > 0
    ids = {n.id_ for n in idx2.docstore.docs.values()}
    assert any(i.startswith("alpha::") for i in ids)
