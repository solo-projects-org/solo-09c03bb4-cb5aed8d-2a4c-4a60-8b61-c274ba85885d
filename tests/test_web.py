"""Web route tests using Flask's test client."""

from __future__ import annotations

import io
import re

import pytest

from app import create_app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BATCH_DIR", str(tmp_path / "batches"))
    app = create_app()
    app.config.update(TESTING=True)
    with app.test_client() as test_client:
        yield test_client


ROADS = (
    "区号,段号,层号,起点x,起点y,终点x,终点y\n"
    "A,1,1,0,0,200,0\n"
    "B,2,1,200,0,0,0\n"
)
DISEASES = "记录号,原路段,起始比例,结束比例\nR1,A/1/1,0,1\n"


def upload(client, roads=ROADS, diseases=DISEASES):
    return client.post(
        "/process",
        data={
            "roads": (io.BytesIO(roads.encode("utf-8")), "roads.csv"),
            "diseases": (io.BytesIO(diseases.encode("utf-8")), "diseases.csv"),
        },
        content_type="multipart/form-data",
    )


def test_index_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "上传" in response.get_data(as_text=True)


def test_demo_shows_reverse_overlap_and_offers_both_downloads(client):
    response = client.post("/demo")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "本批处理完成" in html
    assert "反向重合" in html
    links = re.findall(r'href="(/download/[^"]+)"', html)
    assert len(links) == 2
    kinds = {link.rsplit("/", 1)[-1] for link in links}
    assert kinds == {"roads", "diseases"}


def test_demo_downloads_are_csv_with_bom(client):
    from urllib.parse import unquote

    for kind, filename in (("roads", "新路段表"), ("diseases", "病害新段对照表")):
        response = client.post("/demo")
        pattern = f'href="/download/([^/]+)/{kind}"'
        token = re.search(pattern, response.get_data(as_text=True)).group(1)
        download = client.get(f"/download/{token}/{kind}")
        assert download.status_code == 200
        assert download.mimetype == "text/csv"
        assert download.data.startswith("﻿".encode())
        disposition = download.headers["Content-Disposition"]
        assert filename in unquote(disposition)
        # An ASCII fallback name lets older clients save a usable file too.
        assert f'filename="{kind}.csv"' in disposition


def test_upload_success_matches_demo_semantics(client):
    response = upload(client)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "本批处理完成" in html
    assert "N00001" in html


def test_upload_failure_shows_record_and_no_downloads(client):
    bad = "记录号,原路段,起始比例,结束比例\nR1,A/1/1,0,1\nR2,Z/9/9,0,1\nR3,A/1/1,0,1.5\n"
    response = upload(client, diseases=bad)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "本批未生成任何结果" in html
    assert "R2" in html and "R3" in html
    assert "/download/" not in html


def test_upload_missing_file_is_rejected(client):
    response = client.post(
        "/process",
        data={"roads": (io.BytesIO(ROADS.encode("utf-8")), "roads.csv")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "病害表" in response.get_data(as_text=True)


def test_unknown_download_token_is_gone(client):
    assert client.get("/download/unknown-token/roads").status_code == 410


def test_download_kind_is_validated(client):
    response = client.post("/demo")
    token = re.search(r'href="/download/([^/]+)/roads"', response.get_data(as_text=True)).group(1)
    assert client.get(f"/download/{token}/secrets").status_code == 404


def test_health(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_header_error_is_reported_not_crashed(client):
    response = upload(client, roads="区号,段号\nA,1\n")
    assert response.status_code == 200
    assert "缺少列" in response.get_data(as_text=True)


def test_gbk_encoded_upload_is_decoded(client):
    roads = ROADS.encode("gb18030")
    diseases = DISEASES.encode("gb18030")
    response = client.post(
        "/process",
        data={
            "roads": (io.BytesIO(roads), "roads.csv"),
            "diseases": (io.BytesIO(diseases), "diseases.csv"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert "本批处理完成" in response.get_data(as_text=True)


# --------------------------------------------------------------------------
# Batch storage: memory-bounded downloads and concurrent cleanup


def _token_for(client, kind="roads"):
    response = client.post("/demo")
    token = re.search(
        rf'href="/download/([^/]+)/{kind}"', response.get_data(as_text=True)
    ).group(1)
    return token


def test_download_reads_only_the_requested_table(client, tmp_path):
    """A memory-tight worker must not load the other table just to serve one."""
    token = _token_for(client)
    # Remove the table we are *not* asking for.  The requested download must
    # still succeed, which is only possible if get() no longer reads both files.
    (tmp_path / "batches" / token / "roads.csv").unlink()
    response = client.get(f"/download/{token}/diseases")
    assert response.status_code == 200
    assert response.data.startswith("﻿".encode())
    # And the now-missing table is reported as gone rather than crashing.
    assert client.get(f"/download/{token}/roads").status_code == 410


def _wsgi_get(app, path):
    from werkzeug.test import EnvironBuilder

    environ = EnvironBuilder(path=path, method="GET").get_environ()
    status = {}

    def start_response(status_line, headers, exc_info=None):
        status["line"] = status_line
        status["headers"] = dict(headers)

    iterator = app.wsgi_app(environ, start_response)
    return iterator, status


def test_download_streams_instead_of_reading_whole_file(client):
    """The body is a seekable file wrapper, not a bytes blob."""
    from werkzeug.wsgi import FileWrapper

    app = client.application
    token = _token_for(client)
    iterator, status = _wsgi_get(app, f"/download/{token}/roads")
    try:
        assert status["line"].startswith("200")
        assert isinstance(iterator, FileWrapper)
        assert iterator.seekable()
        # Iterating yields fixed-size chunks rather than one giant read.
        chunk = next(iterator)
        assert 0 < len(chunk) <= 8192
    finally:
        iterator.close()


def test_download_in_flight_survives_purge(client, tmp_path):
    """Once headers are out, deleting the batch must not truncate the transfer."""
    from pathlib import Path

    app = client.application
    token = _token_for(client)
    directory = tmp_path / "batches" / token
    on_disk = (directory / "roads.csv").read_bytes()

    iterator, status = _wsgi_get(app, f"/download/{token}/roads")
    try:
        assert status["line"].startswith("200")
        first = next(iterator)

        # A purge removes the whole batch while the download is still open.
        import shutil

        shutil.rmtree(directory)
        assert not directory.exists()

        body = first + b"".join(iterator)
        assert body == on_disk
    finally:
        iterator.close()


def test_purge_is_safe_when_a_peer_already_removed_the_entry(client, tmp_path):
    from app import BatchStore

    store = BatchStore(tmp_path / "batches")
    token = _token_for(client)
    directory = tmp_path / "batches" / token
    assert directory.is_dir()

    # First worker purges; a second worker racing on the same entry must not
    # raise or damage the newly written batch's token.
    store._remove(directory)
    store._remove(directory)  # no FileNotFoundError
    assert not directory.exists()


def test_put_succeeds_when_a_peer_wins_the_purge_race(tmp_path, monkeypatch):
    """The page must still get a token even if cleanup loses a race.

    With two workers, one can be inside ``_purge`` looking at an expired
    directory while the other removes it.  The loser must not turn a finished
    batch into an HTTP error.
    """
    import json
    import shutil
    import time

    from app import BATCH_TTL_SECONDS, BatchStore

    root = tmp_path / "batches"
    store = BatchStore(root)
    expired = store.put(_result())
    meta_path = root / expired / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["created"] = time.time() - BATCH_TTL_SECONDS - 1
    meta_path.write_text(json.dumps(meta))

    original_remove = BatchStore._remove

    def remove_losing_race(directory):
        # A peer deleted the same expired entry a moment before us.
        if directory.name == expired:
            shutil.rmtree(directory, ignore_errors=True)
        original_remove(directory)

    monkeypatch.setattr(BatchStore, "_remove", staticmethod(remove_losing_race))

    token = store.put(_result())  # old code raised FileNotFoundError here
    assert token != expired
    assert (root / token / "roads.csv").is_file()
    assert (root / token / "diseases.csv").is_file()


def test_concurrent_purge_keeps_fresh_batches_downloadable(client, tmp_path):
    """Two workers cleaning the same expired batch must not hurt a new one."""
    import json
    import threading
    import time

    from app import BATCH_TTL_SECONDS, BatchStore

    root = tmp_path / "batches"
    store_a = BatchStore(root)
    store_b = BatchStore(root)
    fresh_token = store_a.put(_result())
    expired_tokens = []
    for _ in range(6):
        expired = store_b.put(_result())
        meta_path = root / expired / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["created"] = time.time() - BATCH_TTL_SECONDS - 1
        meta_path.write_text(json.dumps(meta))
        expired_tokens.append(expired)

    errors = []
    barrier = threading.Barrier(2)

    def purge(store):
        try:
            barrier.wait()
            for _ in range(20):
                store._purge()
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=purge, args=(store,)) for store in (store_a, store_b)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    for token in expired_tokens:
        assert not (root / token).exists()
    # The fresh batch finished before the concurrent sweeps; both workers still
    # hand its token to a downloader, and both tables are intact.
    for store in (store_a, store_b):
        batch = store.get(fresh_token)
        assert batch is not None
        assert batch.directory == root / fresh_token
        for kind in ("roads", "diseases"):
            assert (batch.directory / f"{kind}.csv").stat().st_size > 0


def _result():
    from road_split.pipeline import run_batch

    result = run_batch(ROADS.encode("utf-8"), DISEASES.encode("utf-8"))
    assert result.ok
    return result


def test_expired_batch_returns_410(client, tmp_path):
    from app import BATCH_TTL_SECONDS
    import json
    import time

    token = _token_for(client)
    meta_path = tmp_path / "batches" / token / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["created"] = time.time() - BATCH_TTL_SECONDS - 1
    meta_path.write_text(json.dumps(meta))

    assert client.get(f"/download/{token}/roads").status_code == 410
    assert not (tmp_path / "batches" / token).exists()


def test_missing_table_returns_410(client, tmp_path):
    """A table removed between lookup and open is an expiry, not a 500."""
    token = _token_for(client)
    (tmp_path / "batches" / token / "roads.csv").unlink()
    assert client.get(f"/download/{token}/roads").status_code == 410
