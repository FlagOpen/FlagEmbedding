import gzip
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("faiss")
pytest.importorskip("pytrec_eval")

from FlagEmbedding.evaluation.msmarco import MSMARCOEvalDataLoader


@pytest.fixture
def download(monkeypatch):
    def write_archive(cmd, check):
        assert cmd[:2] == ["wget", "-O"]
        Path(cmd[2]).write_bytes(gzip.compress(b"1\tnew query\n"))

    run = Mock(side_effect=write_archive)
    monkeypatch.setattr("FlagEmbedding.abc.evaluation.data_loader.subprocess.run", run)
    return run


@pytest.fixture
def loader(tmp_path, monkeypatch):
    loader = MSMARCOEvalDataLoader("msmarco", cache_dir=str(tmp_path))
    monkeypatch.setattr(loader, "load_qrels", Mock(return_value={"1": {"doc": 1}}))
    return loader


@pytest.mark.parametrize(
    "cached, force, expected",
    [
        (False, False, "new query"),
        (True, False, "old query"),
        (True, True, "new query"),
    ],
)
def test_msmarco_query_refresh(loader, download, cached, force, expected):
    target = Path(loader.cache_dir) / "msmarco-test2019-queries.tsv"
    if cached:
        target.parent.mkdir()
        target.write_text("1\told query\n", encoding="utf-8")
        if force:
            target.with_suffix(".tsv.gz").write_bytes(gzip.compress(b"1\tstale\n"))
    loader.force_redownload = force

    queries = loader.load_queries(dataset_name="passage", split="dl19")

    assert queries["1"] == expected
    assert target.read_text(encoding="utf-8") == f"1\t{expected}\n"
    assert download.call_count == int(force or not cached)
    loader.force_redownload = False
    download.reset_mock()
    assert loader.load_queries("passage", "dl19")["1"] == expected
    download.assert_not_called()
    assert list(target.parent.iterdir()) == [target]


def test_existing_archive_is_used_without_downloading(loader, download):
    archive = Path(loader.cache_dir) / "msmarco-test2019-queries.tsv.gz"
    archive.parent.mkdir()
    archive.write_bytes(gzip.compress(b"1\tlocal query\n"))

    assert loader.load_queries("passage", "dl19")["1"] == "local query"
    download.assert_not_called()
    assert list(archive.parent.iterdir()) == [archive.with_suffix("")]


@pytest.mark.parametrize("payload", [b"invalid", gzip.compress(b""), gzip.compress(b"partial")[:-4]])
def test_failed_refresh_preserves_cache_and_raises(loader, download, payload):
    target = Path(loader.cache_dir) / "msmarco-test2019-queries.tsv"
    target.parent.mkdir()
    target.write_bytes(b"1\told query\n")
    download.side_effect = lambda cmd, check: Path(cmd[2]).write_bytes(payload)
    loader.force_redownload = True

    with pytest.raises(FileNotFoundError, match="Failed to unzip"):
        loader.load_queries(dataset_name="passage", split="dl19")

    assert target.read_bytes() == b"1\told query\n"
    assert list(target.parent.iterdir()) == [target]
    loader.force_redownload = False
    assert loader.load_queries("passage", "dl19")["1"] == "old query"
    download.assert_called_once()


def test_failed_download_is_discarded_before_retry(loader, download):
    target = Path(loader.cache_dir) / "msmarco-test2019-queries.tsv"
    target.parent.mkdir()
    target.write_bytes(b"1\told query\n")
    loader.force_redownload = True

    def fail_download(cmd, check):
        # A failed transfer can still contain a complete gzip member.
        Path(cmd[2]).write_bytes(gzip.compress(b"1\tincomplete\n"))
        raise subprocess.CalledProcessError(4, cmd)

    successful_download = download.side_effect
    download.side_effect = fail_download
    with pytest.raises(FileNotFoundError, match="Failed to download"):
        loader.load_queries("passage", "dl19")

    assert target.read_bytes() == b"1\told query\n"
    assert list(target.parent.iterdir()) == [target]
    download.side_effect = successful_download
    assert loader.load_queries("passage", "dl19")["1"] == "new query"
    assert list(target.parent.iterdir()) == [target]
