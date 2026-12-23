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


def test_project_env_is_loaded_without_overriding_shell(tmp_path, monkeypatch):
    from cosynth import config

    path = tmp_path / "configs"
    path.mkdir()
    (path / "base.yaml").write_text("a: ${oc.env:COSYNTH_TEST_A}\nb: ${oc.env:COSYNTH_TEST_B}\n")
    (tmp_path / ".env").write_text("COSYNTH_TEST_A=dotenv\nCOSYNTH_TEST_B=dotenv\n")
    monkeypatch.setattr(config, "CONFIG_DIR", path)
    monkeypatch.setenv("COSYNTH_TEST_A", "shell")
    monkeypatch.setenv("COSYNTH_TEST_B", "")
    monkeypatch.delenv("COSYNTH_TEST_B")
    cfg = load_config()
    assert (cfg.a, cfg.b) == ("shell", "dotenv")
