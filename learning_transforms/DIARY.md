# DIARY

## 2026-06-15

### Goal
Fix `run_exp.sh` failure caused by `ModuleNotFoundError: No module named 'ray.tune.log_sync'`.

### Tried
- Checked repository and branch state before editing.
- Reproduced the import failure with `python -c "import tune"`.
- Inspected installed Ray version and Tune sync modules.

### Result
- Installed Ray is `1.8.0`.
- `ray.tune.log_sync` is absent in this Ray version.
- `ray.tune.syncer.wait_for_sync()` is available and is what Ray Tune itself calls at the end of `tune.run()`.
- `python -c "import tune"` succeeds after the compatibility import change.
- A small smoke experiment gets past the Ray Tune import and then fails on a separate missing `apex` dependency from the parent `butterfly` package.
- `../butterfly/butterfly_multiply.py` already falls back to PyTorch when the C++/CUDA extension is unavailable, so Apex should only be needed for optional mixed precision registration of optimized kernels.
- Made Apex registration conditional on `use_extension`; if the extension is unavailable, the PyTorch fallback no longer requires Apex.
- After Apex was fixed, Sacred reported missing config value `b`; added `b = {}` as the default extra Butterfly kwargs.
- A sandboxed smoke run reached `ray.init()` but failed because the sandbox blocks local socket creation.
- An escalated smoke run hung after Ray dashboard startup failed; disabled Ray dashboard startup via `include_dashboard=False`.
- A second escalated smoke run no longer showed the dashboard failure but still did not complete within about 60 seconds, so it was stopped.
- Import checks for `butterfly.butterfly_multiply` and `learning_transforms` pass after the changes.

### Notes
- `run_exp.sh` had an existing mode-only change before this fix; left it untouched.
- The local `tune.py` is copied from an older Ray Tune implementation, so a compatibility import is the smallest targeted fix.

### Next
- Investigate Ray runtime startup separately if full experiments still hang after these import/config fixes.

## 2026-06-15

### Goal
Add progress output to the `learning_transforms.py` main run loop.

### Tried
- Checked repository status and confirmed the project is already on a non-main branch.
- Inspected `learning_transforms.py` and the shared `training.py` trainable loop.

### Result
- The main orchestration loop is in `learning_transforms.py::run`; per-step training progress is handled by Ray Tune and the shared trainable classes.
- Added flushed progress messages for experiment startup, Ray connection mode, Ray Tune start/completion, result filtering, best pre-polish loss, L-BFGS polish progress, best polished loss, and checkpoint writing.
- Replaced the blocking polish `ray.get([...])` with a `ray.wait` loop so progress prints as each polish job finishes while preserving the original sorted trial order.
- `python -m py_compile learning_transforms.py` passes.

### Notes
- Keep the change local to `learning_transforms.py` so related scripts are not affected.

### Next
- Full smoke execution still depends on Ray runtime startup, which was already noted as an environment issue in the earlier diary entry.

## 2026-06-15

### Goal
Stop `learning_transforms.py` from hanging indefinitely in `ray.init`.

### Tried
- Confirmed `../config/redis_address` is absent, so the script takes the local Ray startup path.
- Reproduced the hang outside the sandbox with a small smoke run; it printed `Starting local Ray runtime` and then stalled.
- Tested Ray 1.8 local startup variants, including a loopback IP patch and `local_mode=True`; both still hung.
- Tested a Python `SIGALRM` timeout around `ray.init`; it did not interrupt the hang reliably.

### Result
- Added `start_local_ray = False` to the Sacred config.
- Split Ray setup into `init_ray(start_local_ray)`.
- If `../config/redis_address` exists, the script still connects to that Ray cluster.
- If no Redis address exists, the script now fails fast with a clear error unless run with `start_local_ray=True`.
- Verified `python -m py_compile learning_transforms.py`.
- Verified a smoke command now exits immediately before local `ray.init` with the expected error.

### Notes
- Local Ray startup itself remains an environment/Ray runtime issue; this change prevents silent hangs by default.

### Next
- Use an existing Ray cluster via `../config/redis_address`, or explicitly pass `start_local_ray=True` only when debugging local Ray startup.

## 2026-06-15

### Goal
Explain why local Ray startup hangs.

### Tried
- Inspected `/tmp/ray/session_latest/logs` from the hung local `ray.init()` attempts.
- Checked core Ray startup logs for Redis, GCS, raylet, monitor, and dashboard agent.

### Result
- Redis, GCS, and raylet start successfully and the node registers.
- `dashboard_agent.log` shows repeated dashboard agent crashes while starting the Prometheus metrics exporter.
- The repeated exception is `socket.gaierror: [Errno -5] No address associated with hostname`.
- Raylet keeps relaunching the dashboard agent, and metrics export reports `failed to connect to all addresses`.

### Notes
- The hang is not in the experiment or Tune loop; it is Ray 1.8 local runtime startup waiting on an unhealthy dashboard/metrics agent path.

## 2026-06-15

### Goal
Provide a local solution that lets `learning_transforms.py` experiments run here.

### Tried
- Tested `ray.init(include_dashboard=False, _metrics_export_port=0)`; it still hung.
- Tested `ray start --head --include-dashboard=False`; it still hung.
- Added a local `sitecustomize.py` shim for Ray subprocesses so Prometheus treats an empty bind address as `0.0.0.0`.
- Verified that the shim fixes the dashboard agent crash, but `ray.init()` then hangs later in `services.wait_for_node()` / `GlobalStateAccessor.connect()`.
- Added a serial local runner for the no-cluster case instead of relying on broken local Ray startup.
- Fixed local execution issues exposed by the serial runner:
  - accept bool or list `share_logit`;
  - preload stdlib `profile` so repo `profile.py` does not shadow it during PyTorch optimizer setup;
  - construct Butterfly layers with `fast=False` when the C++ extension is unavailable, so the PyTorch fallback receives the normal twiddle layout.

### Result
- With no `../config/redis_address` and `start_local_ray=False`, the script now runs local serial trials and direct polishing.
- If `../config/redis_address` exists, the script still uses Ray Tune.
- `start_local_ray=True` is retained only for debugging Ray startup.
- `python -m py_compile learning_transforms.py sitecustomize.py` passes.
- Smoke runs passed:
  - `python learning_transforms.py with smoke_test=True ntrials=1 nsteps=1 nmaxepochs=1 cuda=False`
  - `python learning_transforms.py with smoke_test=True ntrials=2 nsteps=1 nmaxepochs=1 cuda=False`

### Notes
- The serial path is slower than Ray but works in this environment and exercises the same `TrainableBP` training and L-BFGS polishing logic.

## 2026-06-15

### Goal
Add more frequent progress output to `learning_transforms.py`.

### Tried
- Inspected the current serial and Ray-compatible execution paths.
- Identified that the quiet waits happen inside each epoch's optimizer loop and inside L-BFGS polishing.

### Result
- Added `progress_interval` Sacred config, defaulting to 50 optimizer steps.
- Overrode `TrainableBP._train()` to print epoch start, optimizer step progress, current loss, and elapsed time.
- Overrode `TrainableBP.polish()` to print every L-BFGS step, best loss, patience counter, elapsed time, and early-stop notice.
- Added serial trial start/completion messages with sampled learning rate, seed, final loss, and elapsed time.
- `python -m py_compile learning_transforms.py sitecustomize.py` passes.
- Verified with `python learning_transforms.py with smoke_test=True ntrials=1 nsteps=2 nmaxepochs=1 cuda=False progress_interval=1`.

### Notes
- For normal runs, pass `progress_interval=10` or `progress_interval=1` for more frequent optimizer-step output.
