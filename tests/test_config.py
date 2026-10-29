from cosynth.config import load_config


def test_base_config_loads():
    cfg = load_config()
    assert cfg.audio.sample_rate == 16000
    assert cfg.paths.data


def test_stage_config_and_overrides(tmp_path):
    stage = tmp_path / "stage.yaml"
    stage.write_text("audio:\n  max_seconds: 5\nn_candidates: 4\n")
    cfg = load_config(stage, overrides=["seed=7"])
    assert cfg.audio.max_seconds == 5
    assert cfg.audio.sample_rate == 16000
    assert cfg.n_candidates == 4
    assert cfg.seed == 7
