"""Training module -- reads a JSON/JSONC config and runs NEP, MTP, or NNMTP training."""

import inspect
import json5
import os
import re
from typing import Any, Dict, List

import torch
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from ai2pot.data import ExtxyzDataset, ExtxyzDataModule
from ai2pot.models.potential_train import LitNep, LitLinearMtp, LitNNMtp
from ai2pot.models.nep.nep_train_utils import NepDescriptorNormCallback
from ai2pot.models.mtp.linear_mtp_train_utils import LinearMtpDescriptorNormCallback
from ai2pot.models.mtp.nn_mtp_train_utils import NNMtpDescriptorNormCallback
from ai2pot.models.potential_train_utils import EnergyShiftCallback

from ai2pot_cli.menu import print_success, print_warning
from ai2pot_cli.zbl_in import format_type_map, load_zbl_in


class _ResumeAdamWCallback(L.Callback):
    """Apply the current run's AdamW mode after Lightning restores optimizer state."""

    def on_train_start(self, trainer, pl_module):
        for optimizer in trainer.optimizers:
            if not isinstance(optimizer, torch.optim.AdamW):
                continue
            # load_state_dict replaces parameter groups, but the constructor
            # defaults still reflect this run's AI2Pot configuration.
            fused = optimizer.defaults.get("fused")
            for group in optimizer.param_groups:
                group["fused"] = fused
                for param in group["params"]:
                    state = optimizer.state.get(param)
                    if not state or "step" not in state:
                        continue
                    # Match AdamW's placement of the scalar step counter.
                    step = state["step"]
                    if fused or group.get("capturable"):
                        state["step"] = step.to(device=param.device, dtype=torch.float32)
                    else:
                        state["step"] = step.cpu()


# When extend_training is enabled, replace the CosineAnnealingLR with a fresh
# one whose T_max = remaining_steps:
#
#   - If current LR > lr_end (training not yet finished): start the new cosine
#     from current_lr, descending smoothly to lr_end.
#   - If current LR ≈ lr_end (previous training completed): first raise the LR
#     to lr_restart, then start a new cosine from there down to lr_end.
class _ExtendTrainingCallback(L.Callback):
    def __init__(self, lr_restart):
        self._lr_restart = lr_restart

    def on_train_start(self, trainer, pl_module):
        opt = trainer.optimizers[0]
        current_lr = opt.param_groups[0]["lr"]
        lr_end = pl_module.lr_end
        lr_start = pl_module.lr_start

        # If the previous training completed (LR already at lr_end), restart
        # from a higher LR so the new cosine has a meaningful decay range.
        if current_lr <= lr_end * 1.1:
            restart = self._lr_restart if self._lr_restart is not None else lr_start * 0.1
            for pg in opt.param_groups:
                pg["lr"] = restart

        steps_per_epoch = trainer.num_training_batches
        current_step = trainer.global_step
        total_steps = trainer.max_epochs * steps_per_epoch
        remaining = max(total_steps - current_step, 1)

        for config in trainer.lr_scheduler_configs:
            sched = config.scheduler
            if isinstance(sched, torch.optim.lr_scheduler.SequentialLR):
                new_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=remaining, eta_min=lr_end)
                for i, sub in enumerate(sched._schedulers):
                    if isinstance(sub, torch.optim.lr_scheduler.CosineAnnealingLR):
                        sched._schedulers[i] = new_cosine
                        return


def _get_dtype(s: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float64": torch.float64,
    }
    if s not in mapping:
        raise ValueError(f"Unsupported torch_float_dtype: {s}. Choose from {list(mapping.keys())}.")
    return mapping[s]


def _resolve_type_map(type_map_cfg, trainset_path: str) -> List[int]:
    if type_map_cfg == "auto":
        return ExtxyzDataset.get_type_map(filename=trainset_path)
    if isinstance(type_map_cfg, list):
        return type_map_cfg
    raise ValueError(f"type_map must be 'auto' or a list of ints, got: {type_map_cfg}")


def _load_config(path: str) -> Dict[str, Any]:
    """Load a JSON/JSONC config file (supports // and /* */ comments)."""
    with open(path, "r") as f:
        return json5.load(f)


def _speedup_kwargs(trainer_cfg: Dict[str, Any], model_cls: type) -> Dict[str, bool]:
    """Translate GPU options to the installed AI2Pot Lightning API."""
    if trainer_cfg.get("accelerator") != "gpu" or "train_speedup" not in trainer_cfg:
        return {}

    options = trainer_cfg["train_speedup"]
    if not isinstance(options, dict):
        raise ValueError("Trainer.train_speedup must be an object")
    parameters = inspect.signature(model_cls.__init__).parameters
    kwargs = {}
    for key in ("use_tt", "use_cuda_graph", "use_fused_adamw"):
        enabled = options.get(key, True)
        if not isinstance(enabled, bool):
            raise ValueError(f"Trainer.train_speedup.{key} must be a boolean")
        arg = "fused_optimizer" if key == "use_fused_adamw" else key
        if arg in parameters:
            kwargs[arg] = enabled
        elif enabled:
            print_warning(f"Installed AI2Pot does not support {key}; skipping it.")

    if kwargs.get("use_cuda_graph"):
        devices = trainer_cfg.get("devices", 1)
        single = (len(devices) == 1 if isinstance(devices, list)
                  else str(devices) == "1")
        if not kwargs.get("use_tt") or not single:
            print_warning("Disabling use_cuda_graph: requires use_tt and one explicit GPU.")
            kwargs["use_cuda_graph"] = False
    return kwargs


def _datamodule_class(trainer_cfg: Dict[str, Any], dataset_cfg: Dict[str, Any]) -> type:
    """Select GPU data caching independently of the model's TT loss."""
    if trainer_cfg.get("accelerator") != "gpu":
        return ExtxyzDataModule
    options = dataset_cfg.get("train_speedup", {})
    if not isinstance(options, dict):
        raise ValueError("Dataset.train_speedup must be an object")
    use_tt = options.get("use_tt", False)
    if not isinstance(use_tt, bool):
        raise ValueError("Dataset.train_speedup.use_tt must be a boolean")
    if not use_tt:
        return ExtxyzDataModule

    from ai2pot import data
    if not hasattr(data, "ExtxyzUsettDataModule"):
        print_warning("Installed AI2Pot lacks ExtxyzUsettDataModule; using ExtxyzDataModule.")
        return ExtxyzDataModule
    return data.ExtxyzUsettDataModule


def run_train(config_path: str) -> None:
    config = _load_config(config_path)

    trainer_cfg: Dict[str, Any] = config["Trainer"]
    model_cfg: Dict[str, Any] = config["Model"]
    dataset_cfg: Dict[str, Any] = config["Dataset"]
    resume_cfg: Dict[str, Any] = config.get("Resume", {})

    # --- Global settings ---
    seed: int = trainer_cfg.get("seed", 42)
    num_threads: int = int(os.environ.get("SLURM_CPUS_PER_TASK", trainer_cfg.get("num_threads", 16)))
    L.seed_everything(seed, workers=True)
    torch.set_num_threads(num_threads)

    dtype: torch.dtype = _get_dtype(dataset_cfg.get("torch_float_dtype", "float32"))

    # --- Resolve type_map ---
    trainset_path: str = dataset_cfg["trainset_path"]
    type_map: List[int] = _resolve_type_map(model_cfg["type_map"], trainset_path)

    # --- Detect model type ---
    if "mtp_level" in model_cfg and "num_neurons" in model_cfg:
        model_type: str = "nnmtp"
    elif "mtp_level" in model_cfg:
        model_type = "mtp"
    else:
        model_type = "nep"
    fit_virial: bool = model_cfg.get("fit_virial", False)

    # --- Validate rcut >= model radius ---
    rcut: float = dataset_cfg["rcut"]
    if model_type in ("mtp", "nnmtp"):
        rmax: float = model_cfg["rmax"]
        if rcut < rmax:
            raise ValueError(
                f"Dataset.rcut ({rcut}) must be >= Model.rmax ({rmax}) for {model_type.upper()}. "
                "Increase rcut or decrease rmax in your config."
            )
    else:
        rmax_radial: float = model_cfg["rmax_radial"]
        if rcut < rmax_radial:
            raise ValueError(
                f"Dataset.rcut ({rcut}) must be >= Model.rmax_radial ({rmax_radial}) for NEP. "
                "Increase rcut or decrease rmax_radial in your config."
            )

    if fit_virial:
        from ase.io import iread as ase_iread
        try:
            first = next(ase_iread(trainset_path))
        except StopIteration:
            raise RuntimeError(f"No frames found in {trainset_path}")
        if "virial" not in first.info:
            raise RuntimeError(
                f"fit_virial=true but no virial data found in {trainset_path}. "
                "Set fit_virial=false in your config."
            )

    # --- ZBL pair parameters (optional) ---
    # A missing zbl.in is not an error: AI2Pot then keeps its built-in per-pair
    # ZBL parameters (zbl_cks_list / zbl_dks_list stay None).
    zbl_in_path = model_cfg.get("zbl_in_path")
    zbl_cks_list = None
    zbl_dks_list = None
    if zbl_in_path and not os.path.isfile(zbl_in_path):
        print_success(f"No zbl.in found at {zbl_in_path}; "
                      "using the AI2Pot default ZBL parameters.")
        zbl_in_path = None
    if zbl_in_path:
        zbl_cks_list, zbl_dks_list, default_pairs = load_zbl_in(zbl_in_path, type_map)
        print_success(
            f"Loaded ZBL parameters from {zbl_in_path} "
            f"({len(type_map) ** 2} element pair(s), type map: {format_type_map(type_map)})")
        if default_pairs:
            print_success(
                f"No ZBL parameters for {len(default_pairs)} element pair(s) in "
                f"{zbl_in_path}; using the AI2Pot default ZBL parameters for: "
                f"{', '.join(default_pairs)}")
        if model_cfg.get("zbl_rmax", 0.0) <= 0.0:
            print_warning("zbl_rmax = 0 disables the ZBL correction; "
                          "the loaded ZBL parameters will not be used.")

    # --- Build Model ---
    # Typewise ZBL is in most cases not suitable for MTP (standard ZBL is
    # recommended there), so MTP falls back to 0.0 instead of the API default.
    default_zbl_typewise_factor = 0.0 if model_type == "mtp" else 0.7
    common_kwargs = dict(
        type_map=type_map,
        umax_num_neigh_atoms=model_cfg["umax_num_neigh_atoms"],
        fit_virial=fit_virial,
        chebyshev_size=model_cfg["chebyshev_size"],
        zbl_rmax=model_cfg.get("zbl_rmax", 0.0),
        zbl_typewise_factor=model_cfg.get("zbl_typewise_factor", default_zbl_typewise_factor),
        zbl_cks_list=zbl_cks_list,
        zbl_dks_list=zbl_dks_list,
        lr_start=model_cfg["lr_start"],
        lr_end=model_cfg["lr_end"],
        e_wgt_start=model_cfg["e_wgt_start"],
        e_wgt_end=model_cfg["e_wgt_end"],
        f_wgt_start=model_cfg["f_wgt_start"],
        f_wgt_end=model_cfg["f_wgt_end"],
        v_wgt_start=model_cfg["v_wgt_start"],
        v_wgt_end=model_cfg["v_wgt_end"],
        max_clip_norm=model_cfg.get("max_clip_norm", 10.0),
        weight_decay=model_cfg.get("weight_decay", 0.0),
    )

    if model_type == "nnmtp":
        lit_model = LitNNMtp(
            **_speedup_kwargs(trainer_cfg, LitNNMtp),
            mtp_level=model_cfg["mtp_level"],
            num_neurons=model_cfg["num_neurons"],
            rmax=model_cfg["rmax"],
            rmin=model_cfg.get("rmin", 0.0),
            **common_kwargs,
        ).to(dtype)
    elif model_type == "mtp":
        lit_model = LitLinearMtp(
            **_speedup_kwargs(trainer_cfg, LitLinearMtp),
            mtp_level=model_cfg["mtp_level"],
            rmax=model_cfg["rmax"],
            rmin=model_cfg.get("rmin", 0.0),
            **common_kwargs,
        ).to(dtype)
    else:
        lit_model = LitNep(
            **_speedup_kwargs(trainer_cfg, LitNep),
            n_radial_basis=model_cfg["n_radial_basis"],
            n_angular_basis=model_cfg["n_angular_basis"],
            l_max=model_cfg["l_max"],
            num_neurons=model_cfg["num_neurons"],
            rmax_radial=model_cfg["rmax_radial"],
            rmax_angular=model_cfg["rmax_angular"],
            **common_kwargs,
        ).to(dtype)

    # --- Build DataModule ---
    data_cls = _datamodule_class(trainer_cfg, dataset_cfg)
    datamodule = data_cls(
        trainset_path=trainset_path,
        validset_path=dataset_cfg["validset_path"],
        testset_path=dataset_cfg.get("testset_path"),
        predict_path=dataset_cfg.get("predict_path"),
        batch_size=dataset_cfg["batch_size"],
        rcut=dataset_cfg["rcut"],
        umax_num_neigh_atoms=model_cfg["umax_num_neigh_atoms"],
        pbc_xyz=dataset_cfg["pbc_xyz"],
        sort=dataset_cfg.get("sort", False),
        torch_float_dtype=dtype,
        has_virial=fit_virial,
        # Dataset must map atomic numbers with the model's type ordering;
        # a custom type_map list is used verbatim (not re-sorted).
        type_map=type_map,
    )

    # --- Detect resume & build logger ---
    save_dir = trainer_cfg.get("save_dir", "./")
    resume_ckpt: str | None = resume_cfg.get("resume_ckpt")
    is_resume = bool(resume_ckpt)

    if is_resume:
        # Parse version number from the checkpoint path so resumed training
        # stays in the same lightning_logs/version_X/ directory.
        m = re.search(r"version_(\d+)", resume_ckpt)
        ver = int(m.group(1)) if m else None
        csv_logger = CSVLogger(save_dir=save_dir, version=ver)
    else:
        csv_logger = CSVLogger(save_dir=save_dir)

    ckpt_dir = os.path.join(csv_logger.log_dir, "checkpoints")

    # CSVLogger opens metrics.csv in 'w' mode to write the header on first
    # log, which would overwrite history when resuming into the same version.
    # Rename the old file so it's preserved, then merge back after training.
    metrics_path = os.path.join(csv_logger.log_dir, "metrics.csv")
    metrics_prev = None
    if is_resume and os.path.isfile(metrics_path):
        metrics_prev = metrics_path + ".prev"
        os.rename(metrics_path, metrics_prev)

    # --- Build Callbacks ---
    callbacks = []
    callbacks.append(ModelCheckpoint(
        dirpath=ckpt_dir,
        save_top_k=3,
        monitor="train/mse",
        mode="min",
        every_n_epochs=1,
        save_last=True,
        save_on_train_epoch_end=True,
    ))

    lr_restart = resume_cfg.get("lr_restart")
    if lr_restart is not None:
        callbacks.append(_ExtendTrainingCallback(lr_restart))

    if is_resume:
        callbacks.append(_ResumeAdamWCallback())
    else:
        if trainer_cfg.get("enable_descriptor_norm", True):
            if model_type == "nnmtp":
                callbacks.append(NNMtpDescriptorNormCallback())
            elif model_type == "mtp":
                callbacks.append(LinearMtpDescriptorNormCallback())
            else:
                callbacks.append(NepDescriptorNormCallback())
        if trainer_cfg.get("enable_energy_shift", False):
            callbacks.append(EnergyShiftCallback())

    # --- Build Trainer ---
    trainer = L.Trainer(
        max_epochs=trainer_cfg["max_epochs"],
        accelerator=trainer_cfg.get("accelerator", "auto"),
        devices=trainer_cfg.get("devices", 1),
        limit_val_batches=trainer_cfg.get("limit_val_batches", 0),
        log_every_n_steps=trainer_cfg.get("log_every_n_steps", 500),
        enable_progress_bar=trainer_cfg.get("enable_progress_bar", False),
        logger=csv_logger,
        callbacks=callbacks,
    )

    # --- Run ---
    trainer.fit(model=lit_model, datamodule=datamodule, ckpt_path=resume_ckpt)

    # --- Prepend old metrics on resume (CSVLogger overwrites the header) ---
    if metrics_prev is not None:
        with open(metrics_prev, 'r') as f:
            old = f.read()
        with open(metrics_path, 'r') as f:
            new = f.read()
        old_lines = [l for l in old.strip().split('\n') if l]
        new_lines = [l for l in new.strip().split('\n') if l]
        # Both have the same header; skip the duplicate from the new file.
        merged = '\n'.join(old_lines + new_lines[1:]) + '\n'
        with open(metrics_path, 'w') as f:
            f.write(merged)
        os.remove(metrics_prev)
