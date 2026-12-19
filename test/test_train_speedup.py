"""Check CLI speedup settings without launching a Trainer."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai2pot_cli.train import (
    _fast_device, _ResumeAdamWCallback, _datamodule_class, _speedup_kwargs, _trainer_factory,
)


class CurrentModel:
    def __init__(self, use_tt=False, use_cuda_graph=False, fused_optimizer=False):
        pass


class TTOnlyModel:
    def __init__(self, use_tt=False):
        pass


class TrainSpeedupTest(unittest.TestCase):
    def test_resume_adamw(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            for fused in (None, True):
                if device == "cpu" and fused:
                    continue
                with self.subTest(device=device, fused=fused):
                    p = torch.nn.Parameter(torch.ones(2, device=device))
                    p.grad = torch.ones_like(p)
                    old = torch.optim.AdamW([p], lr=0.01)
                    old.step()
                    checkpoint = old.state_dict()
                    checkpoint["param_groups"][0]["fused"] = None if fused else True
                    opt = torch.optim.AdamW([p], fused=fused)
                    opt.load_state_dict(checkpoint)
                    state = opt.state[p]
                    moment = state["exp_avg"].clone()
                    _ResumeAdamWCallback().on_train_start(SimpleNamespace(optimizers=[opt]), None)
                    self.assertIs(opt.param_groups[0]["fused"], fused)
                    self.assertEqual(opt.param_groups[0]["lr"], 0.01)
                    self.assertEqual(state["step"].device.type, device if fused else "cpu")
                    self.assertEqual(state["step"].item(), 1)
                    torch.testing.assert_close(state["exp_avg"], moment)
                    opt.step()
                    self.assertEqual(state["step"].item(), 2)

    def test_dataset_cache(self):
        from ai2pot.data import ExtxyzDataModule, ExtxyzUsettDataModule

        trainer = {"accelerator": "gpu", "train_speedup": {"use_tt": False}}
        dataset = {"train_speedup": {"use_tt": True}}
        self.assertIs(_datamodule_class(trainer, dataset), ExtxyzUsettDataModule)
        self.assertIs(_datamodule_class({"accelerator": "cpu"}, dataset), ExtxyzDataModule)
        self.assertIs(_datamodule_class(trainer, {}), ExtxyzDataModule)
        trainer["train_speedup"]["use_tt"] = True
        dataset["train_speedup"]["use_tt"] = False
        self.assertIs(_datamodule_class(trainer, dataset), ExtxyzDataModule)
        dataset["train_speedup"]["use_tt"] = "false"
        with self.assertRaisesRegex(ValueError, "Dataset.train_speedup.use_tt"):
            _datamodule_class(trainer, dataset)

    def test_gpu(self):
        cfg = {"accelerator": "gpu", "train_speedup": {}}
        self.assertEqual(_speedup_kwargs(cfg, CurrentModel),
                         dict(use_tt=True, use_cuda_graph=True, fused_optimizer=True))
        cfg["train_speedup"]["use_fused_adamw"] = False
        self.assertEqual(_speedup_kwargs(cfg, CurrentModel),
                         dict(use_tt=True, use_cuda_graph=True, fused_optimizer=False))
        self.assertEqual(_speedup_kwargs(cfg, TTOnlyModel), dict(use_tt=True))

    def test_fast_trainer_fallback(self):
        from lightning import Trainer
        from ai2pot.data import ExtxyzDataModule, ExtxyzUsettDataModule

        options = dict(use_tt=True, use_cuda_graph=True, fused_optimizer=True)
        self.assertIs(_trainer_factory(0, ExtxyzDataModule, options), Trainer)
        self.assertIs(_trainer_factory(0, ExtxyzUsettDataModule, {"use_tt": True}), Trainer)
        for api in (None, SimpleNamespace(FastTrainer=object)):
            with patch.dict(sys.modules, {"ai2pot.trainer": api}):
                self.assertIs(_trainer_factory(0, ExtxyzUsettDataModule, options), Trainer)

    def test_fast_trainer(self):
        self.assertIsNone(_fast_device({}, {}))
        opts = dict(use_fast_trainer=True)
        cfg = dict(accelerator="gpu", train_speedup=opts, devices=[2])
        data = dict(train_speedup=dict(use_tt=True))
        self.assertEqual(_fast_device(cfg, data), 2)
        self.assertEqual(_fast_device(dict(cfg, limit_val_batches=1), data), 2)
        for override in (dict(accelerator="cpu"), dict(devices=2)):
            self.assertIsNone(_fast_device({**cfg, **override}, data))
        self.assertIsNone(_fast_device(cfg, {}))
        for key in ("use_tt", "use_cuda_graph", "use_fused_adamw"):
            self.assertIsNone(_fast_device(dict(cfg, train_speedup={**opts, key: False}), data))
        opts["use_fast_trainer"] = "true"
        with self.assertRaises(ValueError):
            _fast_device(cfg, data)

    def test_graph_dependencies(self):
        cfg = {"accelerator": "gpu", "train_speedup": {}, "devices": [0, 1]}
        self.assertFalse(_speedup_kwargs(cfg, CurrentModel)["use_cuda_graph"])
        cfg["devices"] = [0]
        self.assertTrue(_speedup_kwargs(cfg, CurrentModel)["use_cuda_graph"])
        cfg["train_speedup"]["use_tt"] = False
        self.assertEqual(_speedup_kwargs(cfg, CurrentModel),
                         dict(use_tt=False, use_cuda_graph=False, fused_optimizer=True))

    def test_cpu_and_legacy(self):
        cfg = {"accelerator": "gpu"}
        self.assertEqual(_speedup_kwargs(cfg, CurrentModel), {})
        cfg["train_speedup"] = {"use_tt": "false"}
        with self.assertRaisesRegex(ValueError, "use_tt"):
            _speedup_kwargs(cfg, CurrentModel)
        cfg["accelerator"] = "cpu"
        self.assertEqual(_speedup_kwargs(cfg, CurrentModel), {})


if __name__ == "__main__":
    unittest.main()
