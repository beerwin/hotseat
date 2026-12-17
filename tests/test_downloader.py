"""Downloads of split GGUFs: every part is fetched and required."""

from pathlib import Path

from hotseat import downloader
from hotseat.registry import ModelSpec


def test_split_models_need_and_download_every_part(tmp_path, monkeypatch):
    assert downloader.split_parts("a/m-00001-of-00003.gguf") == ["a/m-00001-of-00003.gguf", "a/m-00002-of-00003.gguf",
                                                                 "a/m-00003-of-00003.gguf"]
    assert downloader.split_parts("m.gguf") == ["m.gguf"]
    spec = ModelSpec(id="q", repo="org/q-GGUF", file="Q4/q-00001-of-00002.gguf", mmproj="mmproj.gguf")
    fetched = []

    def fake_download(repo_id, filename, local_dir):
        fetched.append(filename)
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    files = downloader.expected_files(spec, tmp_path)
    files.model.parent.mkdir(parents=True)
    files.model.write_bytes(b"x")                          # only the first part is there
    assert not downloader.is_downloaded(spec, tmp_path)
    got = downloader.ensure_downloaded(spec, tmp_path)
    assert fetched == ["Q4/q-00002-of-00002.gguf", "mmproj.gguf"]
    assert got.model.name == "q-00001-of-00002.gguf" and downloader.is_downloaded(spec, tmp_path)
