"""GPU integration. Pass an EFV extxyz with >= 9 frames and a fresh output directory."""
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

import json5
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai2pot_cli.main import main as cli_main
from ai2pot.trainer import FastTrainer


def run_checked(path, fast):
    factory = FastTrainer.with_lightning_io
    with patch.object(FastTrainer, "with_lightning_io", wraps=factory) as build:
        with patch.object(sys, "argv", ["ai2pot-cli", "train", "-i", str(path)]):
            cli_main()
        assert build.call_count == int(fast), (path, build.call_count)


def rows(folder):
    with (folder/"metrics.csv").open() as f:
        return list(csv.DictReader(f))


def compare(a, b):
    x, y = rows(a), rows(b)
    assert x and len(x) == len(y), (len(x), len(y))
    assert (a/"hparams.yaml").read_bytes() == (b/"hparams.yaml").read_bytes()
    for l, r in zip(x, y):
        assert l.keys() == r.keys()
        for k in l:
            if not l[k] or k in ("step", "epoch"):
                assert l[k] == r[k], (k, l, r)
            else:
                torch.testing.assert_close(float(l[k]), float(r[k]), atol=2e-5, rtol=2e-4,
                                           msg=lambda m: f"{k}: {m}")
    ck = "checkpoints/last.ckpt"
    left, right = (torch.load(p/ck, map_location="cpu", weights_only=False) for p in (a,b))
    assert left.keys() == right.keys()
    for k in ("epoch", "global_step", "hyper_parameters", "lr_schedulers", "loops"):
        assert left[k] == right[k], (k, left[k], right[k])
    assert left["callbacks"].keys() == right["callbacks"].keys()
    for k in ("optimizer_states", "state_dict"):
        torch.testing.assert_close(left[k], right[k], atol=2e-5, rtol=2e-4)
    assert {p.name for p in (a/"checkpoints").glob("*.ckpt")} == {
        p.name for p in (b/"checkpoints").glob("*.ckpt")}
    print("PASS", a, b, len(x), left["global_step"], flush=True)


def main(source, root):
    root.mkdir()
    with source.open() as src, (root/"small.xyz").open("w") as out:
        for _ in range(9):
            count = src.readline()
            out.write(count)
            for _ in range(int(count)+1):
                out.write(src.readline())
    valid = root/"valid.xyz"
    valid.write_bytes((root/"small.xyz").read_bytes())
    templates = Path(__file__).resolve().parents[1]/"ai2pot_cli"/"templates"
    for model in ("mtp","nep","nnmtp"):
        tpl = templates/f"{model}_train.jsonc"
        cfg = json5.loads(tpl.read_text())
        cfg["Dataset"].update(batch_size=4, trainset_path=str(root/"small.xyz"),
                              validset_path=str(root/"small.xyz"),
                              torch_float_dtype="float64" if model=="nnmtp" else "float32")
        cfg["Trainer"].update(enable_progress_bar=False, log_every_n_steps=2,
                              limit_val_batches=1.0 if model=="mtp" else 1,
                              enable_energy_shift=model=="nep", num_threads=4)
        cfg["Model"].update(fit_virial=model!="nep",max_clip_norm=.25, weight_decay=.01)
        dirs = []
        for i in range(2):
            base = root/f"{model}{i}"
            dirs.append(base/"lightning_logs"/"version_0")
        for epoch in (3,4,5):
            if epoch == 4:
                cfg["Trainer"].update(limit_val_batches=0, log_every_n_steps=500)
            if epoch == 5:
                cfg["Trainer"].update(limit_val_batches=1, log_every_n_steps=1)
            for i,folder in enumerate(dirs):
                fast = bool(i) if epoch!=4 else not i
                cfg["Trainer"].update(max_epochs=epoch,save_dir=str(folder.parents[1]))
                cfg["Trainer"]["train_speedup"]["use_fast_trainer"]=fast
                cfg["Resume"].update(resume_ckpt=str(folder/"checkpoints/last.ckpt") if epoch>3 else None,
                                     lr_restart=.001 if epoch==5 else None)
                path = root/f"{model}-{i}-{epoch}.jsonc"
                path.write_text(json.dumps(cfg))
                run_checked(path, fast)
            compare(*dirs)
            assert len(list((dirs[0]/"checkpoints").glob("*.ckpt"))) == 4

    # Exercise non-default MTP options through the same JSONC parser.
    from ai2pot.data import ExtxyzDataset
    tpl = templates/"mtp_train.jsonc"
    cfg = json5.loads(tpl.read_text())
    types = ExtxyzDataset.get_type_map(filename=str(root/"small.xyz"))[::-1]
    zbl = root/"zbl.in"
    zbl.write_text(f"{types[0]}-{types[0]} 0.18 0.51 0.28 0.03 3.2 0.94 0.4 0.2\n")
    cfg["Model"].update(type_map=types, zbl_in_path=str(zbl), fit_virial=False,
                        lr_start=.002, lr_end=.0002, e_wgt_start=1.5, f_wgt_end=.2)
    cfg["Dataset"].update(batch_size=5, sort=True, torch_float_dtype="float64",
                          trainset_path=str(root/"small.xyz"), validset_path=str(valid),
                          testset_path=str(valid), predict_path=str(valid))
    cfg["Trainer"].update(max_epochs=2, devices=[0], seed=123, num_threads=4,
                          enable_progress_bar=True, enable_descriptor_norm=False,
                          enable_energy_shift=True, limit_val_batches=1, log_every_n_steps=1)
    dirs = []
    for fast in (False, True):
        base = root/f"custom-{fast}"
        dirs.append(base/"lightning_logs"/"version_0")
        cfg["Trainer"]["save_dir"] = str(base)
        cfg["Trainer"]["train_speedup"]["use_fast_trainer"] = fast
        path = root/f"custom-{fast}.jsonc"
        path.write_text(json.dumps(cfg))
        run_checked(path, fast)
    compare(*dirs)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
