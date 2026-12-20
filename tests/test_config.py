from offai import config


def test_label_schemes():
    assert config.LABEL_SCHEMES["safety"] == {0: "benign", 1: "injection", 2: "harmful_request"}
    assert config.LABEL_SCHEMES["binary"] == {0: "benign", 1: "attack"}
    assert config.PRIMARY_VARIANT in config.LABEL_SCHEMES


def test_five_seeds():
    assert config.SEEDS == (42, 43, 44, 45, 46)


def test_locked_dir_is_separate_from_training_data():
    assert config.DATA_LOCKED != config.DATA_PROCESSED
    assert config.DATA_LOCKED.parent == config.DATA_DIR
