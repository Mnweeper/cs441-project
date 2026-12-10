"""Tests for the remote-zip range reader (works offline via LocalRangeFetcher)."""

import zipfile

import pytest

from src.data.download import LocalRangeFetcher, RemoteZip, _read_pool


def test_central_directory_matches_zipfile(metadata_zip):
    local = zipfile.ZipFile(metadata_zip)
    remote = RemoteZip(LocalRangeFetcher(metadata_zip))
    assert set(remote.members) == set(local.namelist())
    for name, member in remote.members.items():
        info = local.getinfo(name)
        assert member.file_size == info.file_size, name
        assert member.compress_size == info.compress_size, name


@pytest.mark.parametrize("name", ["fma_metadata/README.txt", "fma_metadata/genres.csv"])
def test_member_bytes_are_identical(metadata_zip, name):
    local = zipfile.ZipFile(metadata_zip)
    remote = RemoteZip(LocalRangeFetcher(metadata_zip))
    assert remote.read(name) == local.read(name)


def test_bzip2_member_is_decompressed(metadata_zip):
    # the FMA metadata archive is bzip2-compressed (method 12)
    local = zipfile.ZipFile(metadata_zip)
    info = local.getinfo("fma_metadata/genres.csv")
    assert info.compress_type == zipfile.ZIP_BZIP2
    remote = RemoteZip(LocalRangeFetcher(metadata_zip))
    text = remote.read("fma_metadata/genres.csv").decode("utf-8")
    assert text.splitlines()[0].startswith("genre_id")
    assert "Shoegaze" in text


def test_unknown_member_raises(metadata_zip):
    remote = RemoteZip(LocalRangeFetcher(metadata_zip))
    with pytest.raises(KeyError):
        remote.read("fma_metadata/does_not_exist.csv")


def test_local_fetcher_rejects_bad_range(metadata_zip):
    fetcher = LocalRangeFetcher(metadata_zip)
    with pytest.raises(ValueError):
        fetcher.fetch(fetcher.size - 1, fetcher.size + 10)


def test_pool_csv_has_expected_schema(pool_csv):
    rows = _read_pool(pool_csv)
    assert rows, "pool should not be empty"
    track_id, relpath = rows[0]
    assert isinstance(track_id, int)
    assert relpath.endswith(".mp3")
    assert "/" in relpath
