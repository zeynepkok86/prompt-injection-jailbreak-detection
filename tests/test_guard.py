import json

import pytest

from offai.guard import LockedSplitError, assert_not_locked, freeze, open_locked


@pytest.fixture()
def env(tmp_path):
    locked = tmp_path / "data" / "locked"
    locked.mkdir(parents=True)
    (locked / "promptshield_test.parquet").write_bytes(b"x")
    return {
        "locked_dir": locked,
        "freeze_file": tmp_path / "artifacts" / "freeze.json",
        "access_log": tmp_path / "artifacts" / "test_access_log.jsonl",
        "train_file": tmp_path / "data" / "processed" / "train.parquet",
    }


def _open(env, name="promptshield_test.parquet", reason="final test"):
    return open_locked(
        name,
        reason=reason,
        locked_dir=env["locked_dir"],
        freeze_file=env["freeze_file"],
        access_log=env["access_log"],
    )


def test_training_code_cannot_read_locked_dir(env):
    with pytest.raises(LockedSplitError):
        assert_not_locked(env["locked_dir"] / "promptshield_test.parquet", env["locked_dir"])


def test_training_code_can_read_normal_files(env):
    assert assert_not_locked(env["train_file"], env["locked_dir"]) == env["train_file"]


def test_open_locked_fails_without_freeze(env):
    with pytest.raises(LockedSplitError):
        _open(env)
    assert not env["access_log"].exists()


def test_open_locked_succeeds_once_after_freeze_and_logs(env):
    freeze("lr_tfidf_v1", {"type": "argmax"}, freeze_file=env["freeze_file"])
    path = _open(env)
    assert path.name == "promptshield_test.parquet"
    records = [json.loads(x) for x in env["access_log"].read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["model_id"] == "lr_tfidf_v1"


def test_second_access_in_same_freeze_is_rejected(env):
    freeze("lr_tfidf_v1", {"type": "argmax"}, freeze_file=env["freeze_file"])
    _open(env)
    with pytest.raises(LockedSplitError):
        _open(env)


def test_freeze_cannot_be_overwritten(env):
    freeze("a", {"type": "argmax"}, freeze_file=env["freeze_file"])
    with pytest.raises(FileExistsError):
        freeze("b", {"type": "argmax"}, freeze_file=env["freeze_file"])


def test_path_traversal_is_rejected(env):
    freeze("a", {"type": "argmax"}, freeze_file=env["freeze_file"])
    with pytest.raises(LockedSplitError):
        _open(env, name="../processed/train.parquet")


def test_empty_reason_is_rejected(env):
    freeze("a", {"type": "argmax"}, freeze_file=env["freeze_file"])
    with pytest.raises(ValueError):
        _open(env, reason="  ")


def _open_rec(env, name="promptshield_test.parquet"):
    return open_locked(name, reason="kurtarma", locked_dir=env["locked_dir"], freeze_file=env["freeze_file"],
                       access_log=env["access_log"], recovery=True)


def test_recovery_needs_prior_access_and_is_allowed_once(env):
    freeze("m", {"decision": "argmax"}, freeze_file=env["freeze_file"])
    with pytest.raises(LockedSplitError):
        _open_rec(env)                      # önceki erişim yokken kurtarma olmaz
    _open(env)
    _open_rec(env)                          # bir kez izinli
    with pytest.raises(LockedSplitError):
        _open_rec(env)                      # ikinci kurtarma yok
    with pytest.raises(LockedSplitError):
        _open(env)
    recs = [json.loads(x) for x in env["access_log"].read_text(encoding="utf-8").splitlines()]
    assert [r.get("recovery", False) for r in recs] == [False, True]
