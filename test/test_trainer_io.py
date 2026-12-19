"""GPU integration. Pass an EFV extxyz with >= 9 frames and a fresh output directory."""
import csv
import json
from pathlib import Path
import sys

import json5
import torch
from ai2pot_cli.train import run_train


def rows(folder):
    with (folder/"metrics.csv").open() as f:
        return list(csv.DictReader(f))


def compare(a, b):
    x, y = rows(a), rows(b)
    assert len(x) == len(y), (len(x), len(y))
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
    for model in ("mtp","nep","nnmtp"):
        tpl = Path(__file__).resolve().parents[1]/"ai2pot_cli"/"templates"/f"{model}_train.jsonc"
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
                run_train(str(path))
            compare(*dirs)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
