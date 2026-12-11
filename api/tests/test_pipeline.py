from pathlib import Path

import pytest

from app.cache.embeddings import CachedEmbedder
from app.ingest.__main__ import main
from app.ingest.pipeline import ingest_path
from conftest import FakeEmbedder

POLICIES = Path(__file__).parents[2] / "data" / "policies"


def write(folder, roles="[hr]", body="## One\n\nAlpha\n\n## Two\n\nBeta\n"):
    folder.mkdir(exist_ok=True)
    meta = f"title: T\ndoc_type: policy\ndepartment: hr\nallowed_roles: {roles}\n"
    (folder / "a.md").write_text(f"---\n{meta}---\n{body}", encoding="utf-8")
    return folder


def rows(conn, sql):
    return conn.execute(sql).fetchall()


def run(conn, folder, embedder):
    return ingest_path(conn, folder, CachedEmbedder(conn, embedder))


def test_second_run_embeds_nothing(conn, embedder, tmp_path):
    folder = write(tmp_path / "policies")
    first = run(conn, folder, embedder)
    calls = embedder.calls
    second = run(conn, folder, embedder)
    assert (first.ingested, first.chunks) == (1, 2)
    assert (second.ingested, second.skipped) == (0, 1)
    assert embedder.calls == calls
    assert rows(conn, "SELECT source_path FROM documents") == [("policies/a.md",)]


def test_edited_file_is_replaced_and_only_new_text_is_embedded(conn, embedder, tmp_path):
    folder = write(tmp_path / "policies")
    run(conn, folder, embedder)
    embedder.texts.clear()
    write(folder, body="## One\n\nAlpha\n\n## Two\n\nGamma\n")
    run(conn, folder, embedder)
    assert rows(conn, "SELECT content FROM chunks ORDER BY ordinal") == [("Alpha",), ("Gamma",)]
    assert embedder.texts == ["T\nTwo\nGamma"]


def test_changing_roles_updates_access_without_new_embeddings(conn, embedder, tmp_path):
    folder = write(tmp_path / "policies", roles="[hr, legal]")
    run(conn, folder, embedder)
    calls = embedder.calls
    write(folder, roles="[hr]")
    assert run(conn, folder, embedder).ingested == 1
    assert rows(conn, "SELECT allowed_roles FROM documents") == [(["hr"],)]
    assert embedder.calls == calls


def test_broken_metadata_removes_the_stored_copy(conn, embedder, tmp_path):
    folder = write(tmp_path / "policies")
    run(conn, folder, embedder)
    write(folder, roles="[]")
    summary = run(conn, folder, embedder)
    assert "removed the stored copy" in summary.failed[0]
    assert rows(conn, "SELECT count(*) FROM chunks") == [(0,)]


def test_new_embedding_model_reingests(conn, tmp_path):
    folder = write(tmp_path / "policies")
    run(conn, folder, FakeEmbedder("model-a"))
    other = FakeEmbedder("model-b")
    assert run(conn, folder, other).ingested == 1
    assert other.calls == 1


def test_failed_embedding_leaves_the_old_version(conn, embedder, tmp_path):
    folder = write(tmp_path / "policies")
    run(conn, folder, embedder)

    class Broken(FakeEmbedder):
        def embed(self, texts):
            raise RuntimeError("down")

    write(folder, body="## One\n\nChanged\n")
    with pytest.raises(RuntimeError):
        run(conn, folder, Broken())
    assert rows(conn, "SELECT content FROM chunks ORDER BY ordinal") == [("Alpha",), ("Beta",)]


def test_command_line_ingests_the_shipped_policies(conn, embedder, capsys):
    assert main([str(POLICIES)], embedder=embedder) == 0
    assert "files ingested: 10" in capsys.readouterr().out
    assert main([str(POLICIES)], embedder=embedder) == 0
    assert "unchanged: 10" in capsys.readouterr().out
