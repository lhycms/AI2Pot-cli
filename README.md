# AI2Pot-cli

Copyright © 2025 Hanyu Liu.

AI2Pot-cli is distributed under the GNU General Public License v3.0.

## What is AI2Pot-cli?

**AI2Pot-cli** is the official command-line interface for **AI2Pot** (https://github.com/lhycms/AI2Pot). It provides an interactive and scriptable toolkit for dataset preprocessing, training-input generation, model evaluation, post-processing, and molecular-dynamics deployment.

## Installation

AI2Pot-cli can be installed from source.

```bash
$ git clone https://github.com/lhycms/AI2Pot-cli.git
$ cd AI2Pot-cli
$ pip install .
```

After installation, the command `ai2pot-cli` should be available in the current Python environment.

```bash
$ ai2pot-cli --version
```

## Usage

AI2Pot-cli supports both an interactive menu interface and command-line execution.

### 1. Interactive mode

Run:

```bash
$ ai2pot-cli
```

The following menu will be shown:

```shell
 +--------------------------------------------------------------------------+
 |                       AI2Pot-cli Standard Edition                        |
 |                           Version 1.3.1                                  |
 |                                                                          |
 |                Official Command Line Interface for AI2Pot                |
 |                                                                          |
 |               Developer: Hanyu Liu (hyliu2016@buaa.edu.cn)               |
 |                                                                          |
 |            AI2Pot-cli : https://github.com/lhycms/AI2Pot-cli             |
 |                AI2Pot : https://github.com/lhycms/AI2Pot                 |
 +--------------------------------------------------------------------------+

 =============================== Installation ===============================
  1)  Build AI2Pot Wheel              2)  Install LAMMPS with AI2Pot
 ============================== Preprocessing ===============================
 11)  Convert Dataset                12)  Standardize ExtXYZ
 13)  Analyse Dataset                14)  MTP Active Learning
 15)  AI2Pot-active Plugin           16)  TorchSim Batch MD
 ========================= Potential Training Input =========================
 21)  MTP Training Input             22)  NEP Training Input
 23)  NNMTP Training Input           24)  ZBL Input
 ============================== Postprocessing ==============================
 31)  Plot E/F/V Parity              32)  Plot Learning Curve
 33)  Plot Descriptor Projection     34)  Export TorchScript Model
 35)  Plot ZBL                       36)  Plot EOS
 37)  Predict E/F/V to NPY
 =============================== MD Utilities ===============================
 91)  LAMMPS Runtime Fix             92)  Show Examples
 93)  Print Version
  0)  Quit
 ------------>> 
```

Users can select a task by entering the corresponding number.

Option `15) AI2Pot-active Plugin` delegates to the optional AI2Pot-active package. Install it with `pip install -e /path/to/AI2Pot-active`, or point `AI2POT_ACTIVE_SOURCE` at its source directory. All outputs of the 15) workflow are written to `./initial_training_set/` in the current directory.

Option `16) TorchSim Batch MD` opens a sub-menu for MACE + torch-sim workflows: `161) extxyz → POSCAR` converts the frames of one extxyz file to `./to_relax_vasp_calculations/0/POSCAR`, `1/POSCAR`, ...; `162) CONTCAR → extxyz` collects the converged VASP CONTCAR files from that directory into `./relaxed_structures.xyz` (structures without the OUTCAR convergence marker are skipped and reported at the end, and their 0-based indices are written to `./relaxed_structures_unconverged_indices.txt`); `163) Batch MD Input` writes `torchsim_md.jsonc` (ensemble, timestep and trajectory settings, reading `./relaxed_structures.xyz` by default). The batched MD is launched from the command line:

```shell
ai2pot-cli torchsim-md --input torchsim_md.jsonc
```

`torchsim_md.jsonc` accepts a `batch_size` entry (0 = pass every structure to torch-sim at once; a positive value splits the set into sequential batches). Install the engine with `pip install torch-sim-atomistic` (plus `mace-torch` for the model).

### 2. Command-line mode

AI2Pot-cli can also be used directly from the command line. For example, a training task can be launched using:

```bash
$ ai2pot-cli train --input xxx_train.jsonc
```

where `xxx_train.jsonc` is the training configuration file generated manually or through the interactive input-generation workflow.

For `Trainer.accelerator = "gpu"`, the training templates enable all three
`Trainer.train_speedup` options by default. `use_tt` selects the CUDA training
loss and requires the model's TT library. `use_cuda_graph` requires TT and
one explicitly selected GPU (for example, `devices: 1`). `use_fused_adamw`
enables AI2Pot's `fused_optimizer` independently. The CLI warns and skips
options missing from the installed AI2Pot model API. CPU training ignores
the block. Configurations without the block retain AI2Pot's defaults.

The templates also enable `Dataset.train_speedup.use_tt` independently of
the model loss. With `accelerator: "gpu"`, this selects `ExtxyzUsettDataModule`
to cache the full dataset and neighbor lists on each GPU. Set it to `false`
when memory is limited. CPU runs and configs without this option use
`ExtxyzDataModule`.

### FastTrainer

Set `Trainer.train_speedup.use_fast_trainer` to `true` in MTP, NEP or NNMTP
training inputs. Requires an AI2Pot installation providing
`FastTrainer.with_lightning_io`. A single GPU with TT, CUDA Graph,
fused AdamW and GPU data caching uses the fast training loop.
If a required option is disabled or the installed AI2Pot lacks the integration,
the CLI warns and uses Lightning. The default remains Lightning.

Use the same `ai2pot-cli train -i mtp_train.jsonc` command for both loops.
Both write `hparams.yaml`, `metrics.csv`, the best three checkpoints by
training loss and `checkpoints/last.ckpt` under
`<save_dir>/lightning_logs/version_N/`. To switch loops at an epoch boundary,
set `Resume.resume_ckpt` to the last checkpoint, keep the same `save_dir`,
increase `Trainer.max_epochs` and toggle `use_fast_trainer`. Progress bars
may update less often with FastTrainer. Expect small floating-point differences.

## License

AI2Pot-cli is released under the GNU General Public License v3.0.

See the `LICENSE` file for details.
