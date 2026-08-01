import pytest

from calibrated_code_embeddings.publish_artifacts import stage_artifact


def test_stage_artifact_does_not_mutate_control(tmp_path):
    source = tmp_path / "controls" / "model"
    source.mkdir(parents=True)
    (source / "weights").write_text("immutable")
    release_root = tmp_path / "releases"

    staged = stage_artifact(source, release_root)
    (staged / "README.md").write_text("release metadata")

    assert (source / "weights").read_text() == "immutable"
    assert not (source / "README.md").exists()
    with pytest.raises(FileExistsError):
        stage_artifact(source, release_root)
