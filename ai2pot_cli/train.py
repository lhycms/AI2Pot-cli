"""Training module -- reads a JSON/JSONC config and runs NEP, MTP, or NNMTP training."""

import csv
import inspect
import tempfile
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

    def on_fit_start(self, trainer, pl_module):
        # Pre-integration FastTrainer saved full optimizer/scheduler state,
        # but had no Lightning loop counters or ModelCheckpoint history.
        saved = trainer._checkpoint_connector._loaded_checkpoint
        if not saved or "fast_rng" not in saved or "loops" in saved:
            return
        epochs, steps = saved["epoch"] + 1, saved["global_step"]
        batches = len(trainer.datamodule.train_dataloader())
        if epochs * batches != steps:
            raise ValueError("Old FastTrainer checkpoint needs the original steps per epoch")
        loop = trainer.fit_loop.state_dict()
        for progress in loop["epoch_progress"].values():
            progress.update(ready=epochs, started=epochs, processed=epochs, completed=epochs-1)
        loop["epoch_loop.state_dict"]["_batches_that_stepped"] = steps
        opt = loop["epoch_loop.automatic_optimization.optim_progress"]["optimizer"]
        batch = loop["epoch_loop.batch_progress"]
        batch["is_last_batch"] = True
        for progress in (batch, loop["epoch_loop.scheduler_progress"], opt["step"], opt["zero_grad"]):
            for key, count in (("current", batches), ("total", steps)):
                progress[key] = dict.fromkeys(progress[key], count)
        saved["loops"] = {"fit_loop": loop}
        callback = trainer.checkpoint_callback
        if callback and trainer.ckpt_path:
            last = os.path.join(callback.dirpath, "last.ckpt")
            if os.path.realpath(trainer.ckpt_path) == os.path.realpath(last):
                callback.last_model_path = last
        saved["optimizer_states"][0]["param_groups"][0]["capturable"] = False
        # Older extended runs stored the standalone cosine scheduler.
        schedule = saved["lr_schedulers"][0]
        if "_schedulers" not in schedule:
            wrapper = trainer.lr_scheduler_configs[0].scheduler.state_dict()
            wrapper.update(last_epoch=steps, _last_lr=schedule["_last_lr"])
            wrapper["_schedulers"][-1] = schedule
            saved["lr_schedulers"][0] = wrapper
        print_warning("Imported legacy FastTrainer state. Starting Lightning sampler and best-model history.")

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


def _fast_device(trainer_cfg, dataset_cfg):
    options = trainer_cfg.get("train_speedup", {})
    if not isinstance(options, dict):
        raise ValueError("Trainer.train_speedup must be an object")
    enabled = options.get("use_fast_trainer", False)
    if not isinstance(enabled, bool):
        raise ValueError("Trainer.train_speedup.use_fast_trainer must be a boolean")
    if not enabled:
        return None
    devices = trainer_cfg.get("devices", 1)
    if (type(devices) is int and devices == 1) or devices == "1":
        devices = [0]
    if (trainer_cfg.get("accelerator") != "gpu" or not isinstance(devices, list)
            or len(devices) != 1 or type(devices[0]) is not int or devices[0] < 0):
        print_warning("Using Lightning for this device configuration. FastTrainer requires one explicit GPU.")
        return None
    for key in ("use_tt", "use_cuda_graph", "use_fused_adamw"):
        if options.get(key, True) is not True:
            print_warning(f"Using Lightning because Trainer.train_speedup.{key} is disabled.")
            return None
    cache = dataset_cfg.get("train_speedup", {})
    if not isinstance(cache, dict) or cache.get("use_tt") is not True:
        print_warning("Using Lightning because Dataset.train_speedup.use_tt is disabled.")
        return None
    return devices[0]


def _trainer_factory(device, data_cls, speedup):
    """Resolve the backend before inferring the element order from a GPU cache."""
    if device is None:
        return L.Trainer
    if data_cls is ExtxyzDataModule or not all(
        speedup.get(key) for key in ("use_tt", "use_cuda_graph", "fused_optimizer")
    ):
        print_warning("Using Lightning because AI2Pot lacks required acceleration options.")
        return L.Trainer
    try:
        import ai2pot.trainer as trainer_api
    except ModuleNotFoundError as exc:
        if exc.name != "ai2pot.trainer":
            raise
        trainer_api = None
    factory = getattr(getattr(trainer_api, "FastTrainer", None), "with_lightning_io", None)
    if not callable(factory):
        print_warning("Using Lightning because AI2Pot lacks FastTrainer.with_lightning_io.")
        return L.Trainer
    return factory


def _resume_csv(logger):
    path = os.path.join(logger.log_dir, "metrics.csv")
    if not os.path.isfile(path):
        return
    with open(path, newline="") as file:
        keys = next(csv.reader(file), None)
    if keys:
        with tempfile.TemporaryDirectory(dir=logger.log_dir) as folder:
            backup = os.path.join(folder, "metrics.csv")
            os.replace(path, backup)
            try:
                logger.experiment.metrics_keys = keys
            finally:
                os.replace(backup, path)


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
    trainset_path = dataset_cfg["trainset_path"]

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

    # Select the same model and data options for both training loops.
    model_cls = {"mtp": LitLinearMtp, "nnmtp": LitNNMtp, "nep": LitNep}[model_type]
    speedup = _speedup_kwargs(trainer_cfg, model_cls)
    data_cls = _datamodule_class(trainer_cfg, dataset_cfg)
    fast_device = _fast_device(trainer_cfg, dataset_cfg)
    make_trainer = _trainer_factory(fast_device, data_cls, speedup)
    auto_fast = make_trainer is not L.Trainer and model_cfg["type_map"] == "auto"
    type_map = None if auto_fast else _resolve_type_map(model_cfg["type_map"], trainset_path)

    # --- Build DataModule ---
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

    if auto_fast:
        # Reuse the CUDA cache to infer elements without a second full ASE read.
        # Infer the train order before loading validation (possibly a subset).
        valid_path = datamodule.validset_path
        datamodule.validset_path = None
        try:
            with torch.cuda.device(fast_device):
                datamodule.setup("fit")
        finally:
            datamodule.validset_path = valid_path
        type_map = datamodule.trainset_dataset.type_map
        datamodule.type_map = type_map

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
        model_kwargs = dict(
            mtp_level=model_cfg["mtp_level"],
            num_neurons=model_cfg["num_neurons"],
            rmax=model_cfg["rmax"],
            rmin=model_cfg.get("rmin", 0.0),
        )
    elif model_type == "mtp":
        model_kwargs = dict(
            mtp_level=model_cfg["mtp_level"],
            rmax=model_cfg["rmax"],
            rmin=model_cfg.get("rmin", 0.0),
        )
    else:
        model_kwargs = dict(
            n_radial_basis=model_cfg["n_radial_basis"],
            n_angular_basis=model_cfg["n_angular_basis"],
            l_max=model_cfg["l_max"],
            num_neurons=model_cfg["num_neurons"],
            rmax_radial=model_cfg["rmax_radial"],
            rmax_angular=model_cfg["rmax_angular"],
        )

    lit_model = model_cls(**speedup, **model_kwargs, **common_kwargs).to(dtype)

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

    # Lightning removes metrics.csv when initializing its writer. Preserve
    # the original header so it can append even if validation columns change.
    if is_resume:
        _resume_csv(csv_logger)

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
    trainer = make_trainer(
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
