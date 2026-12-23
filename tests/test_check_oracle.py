import sys

import pytest

from scripts import check_oracle


@pytest.mark.parametrize(("option", "value"), [("--n-clips", "0"), ("--n-clips", "1"), ("--batch-size", "0")])
def test_invalid_counts_stop_before_model_loading(monkeypatch, capsys, option, value):
    monkeypatch.setattr(sys, "argv", ["check_oracle.py", option, value])
    with pytest.raises(SystemExit) as error:
        check_oracle.main()
    assert error.value.code == 2
    assert option in capsys.readouterr().err


def test_too_few_validation_clips(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["check_oracle.py", "--n-clips", "3"])
    monkeypatch.setattr(check_oracle, "read_jsonl", lambda path: [{}, {}])
    with pytest.raises(SystemExit) as error:
        check_oracle.main()
    assert error.value.code == 2
    assert "validation has only 2" in capsys.readouterr().err


def test_empty_reference_folder(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(sys, "argv", ["check_oracle.py", "--references", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        check_oracle.main()
    assert error.value.code == 2
    assert "two WAV files" in capsys.readouterr().err
