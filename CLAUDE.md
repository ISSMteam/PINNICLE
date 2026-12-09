# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

PINNICLE is a Python library for ice-sheet modeling with physics-informed neural networks, built on top of [DeepXDE](https://github.com/lululxvi/deepxde). It supports the TensorFlow, PyTorch, JAX and Paddle backends.

## Environment

PyTorch is the default backend for local work. Before running anything, activate the project's conda environment:

```bash
conda activate pinnicle
```

## Training is slow

Never launch a full training run to check your work. For quick checks, set a small number of epochs (e.g. `hp["epochs"] = [100]` or fewer) and use small examples and data, such as the test fixtures in `examples/dataset/`.

## Commands

```bash
pip install -e .                                   # install from source
pip install git+https://github.com/lululxvi/deepxde.git   # CI uses DeepXDE master, not the PyPI release

pytest tests/ -x                                   # default: run the tests, stop at the first failure
pytest tests/test_pinn.py -x                       # one file
pytest tests/test_physics.py::test_name            # one test

# Other backends are chosen by an env var (or ~/.deepxde/config.json); CI runs every backend
DDE_BACKEND=tensorflow pytest tests/ -x
pytest --cov                                       # with coverage (as in CI)

# Lint as CI does (only syntax errors / undefined names fail the build)
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics

# Docs (Sphinx, published on readthedocs)
make -C docs html
```

CI (`.github/workflows/CI.yml`) runs the tests on Python 3.10–3.12 × {tensorflow, jax, pytorch, paddle}, except paddle on 3.12+. A change must work on every backend.

Tests load real data from `examples/dataset/` (e.g. `Helheim_fastflow.mat`, `fastflow_CF.exp`). `tests/test_examples.py` runs each example script for 5 epochs in a temp directory; it is skipped on JAX.

## Architecture

### Everything is driven by one flat parameter dict
`PINN(params)` (`pinnicle/pinn.py`) takes a single flat dict of hyperparameters. `Parameters` (`pinnicle/parameter.py`) hands that same dict to every sub-parameter class: `TrainingParameter`, `DomainParameter`, `DataParameter`, `NNParameter` and `PhysicsParameter`. Each one only picks up the keys it already defines as attributes (`ParameterBase.set_parameters` uses `hasattr`), so **a new option must get a default in `set_default()`, or it is silently ignored**. The `ParameterBase` constructor always runs in this order: `set_default()` → `set_parameters()` → `update()` → `check_consistency()`.

Nested sections: `params["data"]` is a dict of named datasets, each becoming a `SingleDataParameter`. `params["equations"]` is a dict of `{equation_type: overrides}`, each becoming the matching `EquationParameter` subclass. In `EquationParameter.set_parameters`, a dict value (e.g. `scalar_variables`) is *merged* into the default, not replaced.

`PINN.save_setting` writes `params.param_dict` to `params.json`, and `PINN(loadFrom=path)` rebuilds the model from it. Values computed during setup (FFT `B`/`time_B`, `manual_output_lb/ub`) are written back into `param_dict` so that a reload reproduces the run. Keep these keys' names stable: old experiments depend on them (see the recent revert commit).

### Setup pipeline (`PINN.setup`)
1. `Physics(params.physics)` builds each equation, then merges their local input/output variable lists into global `input_var`/`output_var` lists (in order of first appearance). It then remaps each equation's component indices (`update_id`) and combines bounds and weights (min of the lbs, max of the ubs, max of the data weights). Manual overrides are applied after that.
2. The NN's input/output variables and bounds are set from the physics, not from the user.
3. `Domain` (from an ISSM `.exp` shapefile or a `shapebox`, optionally with time) → `Data.load_data(domain, physics)` → `prepare_training_data`, which merges all datasets into `X`/`sol` dicts keyed by variable name. For transient runs it appends a time column.
4. `update_training_data` makes one `dde.icbc.PointSetBC` per output variable that has data, plus the `additional_loss` terms (`vel`, `sx`, `sy`, `calvingfront` go through `PointSetOperatorBC`). Loss names, weights and functions are ordered as **PDE residuals first, then data terms in `output_var` order**.
5. `dde.data.PDE(geometry, physics.pdes, training_data, ...)`. The input scaling bounds come from the domain bbox; the output bounds are widened to cover the observed data. Then `FNN` (`pinnicle/nn/`) and `dde.Model`.

`train()` loops over `zip(epochs, optimizers)`, recompiling for each stage. Training can therefore chain optimizers, e.g. Adam followed by L-BFGS.

### Plugin registries (subclass to extend)
- **Equations**: `EquationBase` (`physics/equationbase.py`) and `EquationParameter` both register subclasses by their `_EQUATION_TYPE` string through `__init_subclass__`. A new equation needs **a pair of classes with the same `_EQUATION_TYPE`**: an `XxxEquationParameter(EquationParameter, Constants)` with defaults for input/output/bounds/data_weights/residuals/pde_weights/scalar_variables, and an `Xxx(EquationBase)` implementing `_pde` (and `_pde_jax` for JAX). Import the module in `physics/__init__.py` so that registration happens. The existing types are SSA, SSA Taub, SSA First, SSA_VB, SSA_SHELF, SSA_SHELF_VB, MOLHO, MOLHO Taub, MC, Mass transport, MC4MOLHO, Weertman, Time_Invariant, CalvingFront and DUMMY.
- **Data loaders**: `DataBase` (`modeldata/data.py`) registers by `_DATA_TYPE` ("ISSM", "ISSM Light", "mat", "h5", "nc"). The allowed values are also hard-coded in `SingleDataParameter.check_consistency`, so update both.

### Backend handling
`EquationBase.__init__` binds `self.pde` to `_pde` (TF/PyTorch/Paddle) or `_pde_jax` (JAX). In PDE code, use the backend-dispatched helpers from `pinnicle/utils/backends_specified.py` (`slice_column`, `jacobian`, `matmul`, `ppow`, `slice_function_jax`) instead of calling a framework directly. Under JAX the network output is a `(value, function)` tuple, so it needs the JAX variants. `pinnicle/__init__.py` sets DeepXDE's default float to float64 and, on PyTorch, forces the CPU device when MPS is present. Saved model files have backend-specific extensions (`.weights.h5`, `.pt`, `.pdparams`), and `load_model` loads `{save_path}/pinn/model-<epoch>.*`, picking the largest saved epoch ≤ the one requested.

### Units and constants
Physical constants and the default per-variable bounds (`variable_lb`/`variable_ub`) live in `physics/constants.py`. Every class that needs them mixes in `Constants`. Values are in SI units, with velocities in m/s, which is why the data weights are scaled by `yts**2` (seconds per year).
