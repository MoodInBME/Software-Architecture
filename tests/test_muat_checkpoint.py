"""ISU-106: checkpoint STC-rPPG dimuat dengan weights_only=True."""

import pickle

import pytest
import torch

from models.stc_rppg import train as train_mod


def test_checkpoint_pelatihan_termuat(tmp_path):
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.Adadelta(model.parameters(), lr=1.0)
    model(torch.randn(4, 3)).sum().backward()
    opt.step()
    p = tmp_path / "best.pt"
    torch.save({"epoch": 3, "model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                "config": {"training": {"lr": 1.0}}, "val_stats": {"hr_mae": 2.5}, "best_hr_mae": 2.5}, p)
    ck = train_mod.muat_checkpoint(p, "cpu")
    assert ck["epoch"] == 3 and ck["config"]["training"]["lr"] == 1.0
    torch.nn.Linear(3, 2).load_state_dict(ck["model_state"])


class _Objek:
    pass


def test_checkpoint_berisi_objek_lain_ditolak(tmp_path):
    p = tmp_path / "x.pt"
    torch.save({"model_state": {}, "lain": _Objek()}, p)
    with pytest.raises(pickle.UnpicklingError):
        train_mod.muat_checkpoint(p, "cpu")
