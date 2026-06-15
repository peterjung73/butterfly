import os, sys, subprocess
import importlib.util
import sysconfig
package_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, package_dir)
sys.path.insert(0, project_root)
# Add to $PYTHONPATH in addition to sys.path so that ray workers can see
os.environ['PYTHONPATH'] = package_dir + ":" + project_root + ":" + os.environ.get('PYTHONPATH', '')


def load_stdlib_profile():
    profile_path = os.path.join(sysconfig.get_path('stdlib'), 'profile.py')
    spec = importlib.util.spec_from_file_location('profile', profile_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules['profile'] = module


load_stdlib_profile()

import math
from pathlib import Path
import pickle
import random
import time
import copy
from types import SimpleNamespace

import numpy as np

import torch
from torch import nn
from torch import optim

from sacred import Experiment
from sacred.observers import FileStorageObserver, SlackObserver

import ray
from ray.tune import Trainable, Experiment as RayExperiment, sample_from
from ray.tune.sample import Domain
from ray.tune.schedulers import AsyncHyperBandScheduler

from tune import run as tune_run

from butterfly import Butterfly
from butterfly.butterfly_multiply import use_extension as butterfly_extension_available
from butterfly.permutation import Permutation, FixedPermutation, PermutationFactor
from butterfly.utils import bitreversal_permutation
from butterfly.complex_utils import real_to_complex
from training import PytorchTrainable, TrainableMatrixFactorization, N_LBFGS_STEPS_VALIDATION
from target_matrix import named_target_matrix


N_LBFGS_STEPS = 20
N_TRIALS_TO_POLISH = 16


def share_logit_at(config, index):
    share_logit = config['share_logit']
    if isinstance(share_logit, (list, tuple)):
        return share_logit[index]
    return share_logit


def butterfly_kwargs(**kwargs):
    kwargs.setdefault('fast', butterfly_extension_available)
    return kwargs


class TrainableBP(TrainableMatrixFactorization):
    """Product of butterfly matrices and permutation matrices.
    """

    def _setup(self, config):
        device = config['device']
        self.device = device
        size = config['size']
        if isinstance(config['target_matrix'], str):
            self.target_matrix = torch.tensor(named_target_matrix(config['target_matrix'], size), dtype=torch.float).to(device)
        else:
            self.target_matrix = torch.tensor(config['target_matrix'], dtype=torch.float).to(device)
        assert self.target_matrix.shape[0] == self.target_matrix.shape[1], 'Only square matrices are supported'
        assert self.target_matrix.dim() in [2, 3], 'target matrix must be 2D if real of 3D if complex'
        complex = self.target_matrix.dim() == 3 or config['complex']
        torch.manual_seed(config['seed'])
        if config['model'] == 'B':
            self.model = nn.Sequential(
                FixedPermutation(torch.tensor(bitreversal_permutation(size))),
                Butterfly(**butterfly_kwargs(in_size=size, out_size=size, bias=False, complex=complex, ortho_init=True))
            ).to(device)
        elif config['model'] == 'BP':
            self.model = nn.Sequential(
                Permutation(size=size, share_logit=share_logit_at(config, 0)),
                Butterfly(**butterfly_kwargs(in_size=size, out_size=size, bias=False, complex=complex, ortho_init=True))
            ).to(device)
        elif config['model'] == 'PBT':
            self.model = nn.Sequential(
                Butterfly(**butterfly_kwargs(in_size=size, out_size=size, bias=False, complex=complex, increasing_stride=False, ortho_init=True)),
                Permutation(size=size, share_logit=share_logit_at(config, 0))
            ).to(device)
        elif config['model'] == 'BPP':
            self.model = nn.Sequential(
                PermutationFactor(size=size),
                Permutation(size=size, share_logit=share_logit_at(config, 0)),
                Butterfly(**butterfly_kwargs(in_size=size, out_size=size, bias=False, complex=complex, ortho_init=True))
            ).to(device)
        elif config['model'] == 'BPBP':
            self.model = nn.Sequential(
                Permutation(size=size, share_logit=share_logit_at(config, 0)),
                Butterfly(**butterfly_kwargs(in_size=size, out_size=size, bias=False, complex=complex, ortho_init=True)),
                Permutation(size=size, share_logit=share_logit_at(config, 1)),
                Butterfly(**butterfly_kwargs(in_size=size, out_size=size, bias=False, complex=complex, ortho_init=True))
            ).to(device)
        elif config['model'] == 'BBT':
            # param_type = 'regular' if complex else 'perm'
            param_type = config['param']
            self.model = nn.Sequential(
                Butterfly(**butterfly_kwargs(in_size=size, out_size=size, bias=False, complex=complex, param=param_type, increasing_stride=False)),
                Butterfly(**butterfly_kwargs(in_size=size, out_size=size, bias=False, complex=complex, param=param_type, increasing_stride=True))
            )
        elif config['model'][0] == 'T' and (config['model'][1:]).isdigit():
            depth = int(config['model'][1:])
            param_type = config['param']
            self.model = nn.Sequential(
                *[
                Butterfly(**butterfly_kwargs(in_size=size, out_size=size, bias=False, complex=complex, param=param_type, increasing_stride=False))
                    for _ in range(depth)
                ]
            )
        elif config['model'][0:3] == 'BBT' and (config['model'][3:]).isdigit():
            depth = int(config['model'][3:])
            param_type = config['param']
            self.model = nn.Sequential(
                *[
                    nn.Sequential(
                        Butterfly(**butterfly_kwargs(in_size=size, out_size=size, bias=False, complex=complex, param=param_type, increasing_stride=False)),
                        Butterfly(**butterfly_kwargs(in_size=size, out_size=size, bias=False, complex=complex, param=param_type, increasing_stride=True))
                    )
                    for _ in range(depth)
                ]
            )
        elif config['model'][0] == 'B' and (config['model'][1:]).isdigit():
            depth = int(config['model'][1:])
            param_type = config['param']
            self.model = nn.Sequential(
                *[
                Butterfly(**butterfly_kwargs(in_size=size, out_size=size, bias=False, complex=complex, param=param_type, increasing_stride=True))
                    for _ in range(depth)
                ]
            )
        elif config['model'] == 'butterfly':
            # e = int(config['model'][4:])
            self.model = Butterfly(**butterfly_kwargs(in_size=size, out_size=size, complex=complex, **config['bfargs']))
        # elif config['model'][0:3] == 'ODO':
        #     if (config['model'][3:]).isdigit():
        #         width = int(config['model'][3:])
        #         self.model = Butterfly(in_size=size, out_size=size, bias=False, complex=False, param='odo', tied_weight=True, nblocks=0, expansion=width, diag_init='normal')
        #     elif config['model'][3] == 'k':
        #         k = int(config['model'][4:])
        #         self.model = Butterfly(in_size=size, out_size=size, bias=False, complex=False, param='odo', tied_weight=True, nblocks=k, diag_init='normal')

        # non-butterfly transforms
        # elif config['model'][0:2] == 'TL' and (config['model'][2:]).isdigit():
        #     rank = int(config['model'][2:])
        elif config['model'][0:4] == 'rank' and (config['model'][4:]).isdigit():
            rank = int(config['model'][4:])
            self.model = nn.Sequential(
                nn.Linear(size, rank, bias=False),
                nn.Linear(rank, size, bias=False),
            )

        else:
            assert False, f"Model {config['model']} not implemented"

        self.nparameters = sum(param.nelement() for param in self.model.parameters())
        print("Parameters: ", self.nparameters)

        self.optimizer = optim.Adam(self.model.parameters(), lr=config['lr'])
        self.n_steps_per_epoch = config['n_steps_per_epoch']
        self.n_epochs_per_validation = config['n_epochs_per_validation']
        self.progress_interval = int(config.get(
            'progress_interval',
            max(1, self.n_steps_per_epoch // 10)
        ))
        self.progress_interval = max(1, self.progress_interval)
        self.progress_label = (
            f"model={config['model']} target={config['target_matrix']} "
            f"size={size} seed={config['seed']}"
        )
        self.input = torch.eye(size).to(device)
        if complex:
            self.input = real_to_complex(self.input)

    def freeze(self):
        try:
            for i, m in enumerate(self.model):
                if isinstance(m, Permutation) or isinstance(m, PermutationFactor):
                    self.model[i] = FixedPermutation(m.argmax())
        except:
            pass

    def _train(self):
        epoch = getattr(self, '_iteration', 0) + 1
        start_time = time.time()
        print(
            f"[{self.progress_label}] epoch {epoch}: starting "
            f"{self.n_steps_per_epoch} optimization steps",
            flush=True,
        )
        for step in range(1, self.n_steps_per_epoch + 1):
            self.optimizer.zero_grad()
            loss = self.loss()
            loss.backward()
            self.optimizer.step()
            if step == 1 or step == self.n_steps_per_epoch or step % self.progress_interval == 0:
                elapsed = time.time() - start_time
                print(
                    f"[{self.progress_label}] epoch {epoch}: "
                    f"step {step}/{self.n_steps_per_epoch}, "
                    f"loss={loss.item():.6e}, elapsed={elapsed:.1f}s",
                    flush=True,
                )
        loss = loss.item()
        if epoch % self.n_epochs_per_validation == 0:
            print(
                f"[{self.progress_label}] epoch {epoch}: starting validation polish",
                flush=True,
            )
            polished_loss = self.polish(N_LBFGS_STEPS_VALIDATION, save_to_self_model=False)
            loss = min(loss, polished_loss)
            print(
                f"[{self.progress_label}] epoch {epoch}: validation polish done, "
                f"best_loss={loss:.6e}",
                flush=True,
            )
        return {'negative_loss': -loss, 'mean_loss': loss, 'nparameters': self.nparameters}

    def polish(self, nmaxsteps=50, patience=5, threshold=1e-10, save_to_self_model=False):
        if not save_to_self_model:
            model_bak = self.model
            self.model = copy.deepcopy(self.model)
        self.freeze()
        optimizer = optim.LBFGS(filter(lambda p: p.requires_grad, self.model.parameters()))

        def closure():
            optimizer.zero_grad()
            loss = self.loss()
            loss.backward()
            return loss

        start_time = time.time()
        n_bad_steps = 0
        best_loss = float('inf')
        loss = self.loss()
        print(
            f"[{self.progress_label}] polish: starting up to {nmaxsteps} L-BFGS steps",
            flush=True,
        )
        for step in range(1, nmaxsteps + 1):
            loss = optimizer.step(closure)
            loss_value = loss.item()
            if loss_value < best_loss - threshold:
                best_loss = loss_value
                n_bad_steps = 0
            else:
                n_bad_steps += 1
            elapsed = time.time() - start_time
            print(
                f"[{self.progress_label}] polish: step {step}/{nmaxsteps}, "
                f"loss={loss_value:.6e}, best={best_loss:.6e}, "
                f"bad_steps={n_bad_steps}/{patience}, elapsed={elapsed:.1f}s",
                flush=True,
            )
            if n_bad_steps > patience:
                print(
                    f"[{self.progress_label}] polish: stopping early after {step} steps",
                    flush=True,
                )
                break
        if not save_to_self_model:
            self.model = model_bak
        return loss.item()


def polish(trial):
    """Load model from checkpoint, then fix the order of the factor
    matrices (using the largest logits), and re-optimize using L-BFGS to find
    the nearest local optima.
    """
    # Hack: create new instance without call __init__, since trainable.__init__
    # creates result_dir and log_dir in the wrong place (~/ray_results)
    trainable_cls = TrainableBP
    trainable = trainable_cls.__new__(trainable_cls)
    trainable._setup(trial.config)
    trainable.restore(str(Path(trial.logdir) / trial._checkpoint.value))
    loss = trainable.polish(N_LBFGS_STEPS, save_to_self_model=True)
    torch.save(trainable.model.state_dict(), str((Path(trial.logdir) / trial._checkpoint.value).parent / 'polished_model.pth'))

    # round for permutation experiments
    def proj(m):
        if isinstance(m, Butterfly):
            m.round_to_perm()

    trainable.model.apply(proj)
    loss = trainable.loss().item()
    return loss


ex = Experiment('Transform_factorization')
ex.observers.append(FileStorageObserver.create('logs_new'))
slack_config_path = Path('../config/slack.json')  # Add webhook_url there for Slack notification
if slack_config_path.exists():
    ex.observers.append(SlackObserver.from_config(str(slack_config_path)))


@ex.config
def default_config():
    model = 'BP'
    target = 'dft'  # The target matrix to factor ('dft', 'idft', 'dct', 'hadamard')
    size = 8  # Size of matrix to factor, must be power of 2
    complex = False  # Whether to use complex factorization or real factorization
    fixed_order = True  # Whether the order of the factors are fixed
    param = 'regular' # How to constrain the parameters
    lr_min = 1e-4
    lr_max = 1e-2
    ntrials = 20  # Number of trials for hyperparameter tuning
    nsteps = 400  # Number of steps per epoch
    nepochsvalid = 10  # Frequency of validation (polishing), in terms of epochs
    nmaxepochs = 200  # Maximum number of epochs
    result_dir = project_root + '/learning_transforms/results_new'  # Directory to store results
    cuda = torch.cuda.is_available()  # Whether to use GPU
    nthreads = 1  # Number of CPU threads per job
    smoke_test = False  # Finish quickly for testing
    start_local_ray = False  # Start a local Ray runtime if no redis_address file is present
    progress_interval = 50  # Print training progress every this many optimizer steps
    b = {}  # Extra keyword arguments for the Butterfly model



@ex.capture
def transform_experiment(model, target, size, complex, param, lr_min, lr_max, ntrials, nsteps, nepochsvalid, result_dir, cuda, nthreads, smoke_test, progress_interval, b):
    # assert model in ['B', 'BP', 'PBT', 'BPP', 'BPBP', 'BBT', 'BBB'], f'Model {model} not implemented'
    config={
        'model': model,
        'target_matrix': target,
        'size': size,
        'complex': complex,
        # 'share_logit': sample_from(lambda spec: np.random.choice((True, False), size=2)),
        'share_logit': True,
        'bfargs': b,
        'param': param,
        # 'lr': sample_from(lambda spec: math.exp(random.uniform(math.log(1e-4), math.log(5e-1)))),
        'lr': sample_from(lambda spec: math.exp(random.uniform(math.log(lr_min), math.log(lr_max)))),
        'seed': sample_from(lambda spec: random.randint(0, 1 << 16)),
        'n_steps_per_epoch': nsteps,
        'n_epochs_per_validation': nepochsvalid,
        'progress_interval': progress_interval,
        'device': 'cuda' if cuda else 'cpu',
     }
    b_args = '_'.join([k+':'+str(v) for k,v in b.items()])
    commit_id = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD']).strip().decode('utf-8')
    experiment = RayExperiment(
        # name=f'{commit_id}_{target}_factorization_{model}_{complex}_{size}_{param}',
        name=f'{size}_{target}_{model}_{b_args}_c{complex}_{commit_id}',
        run=TrainableBP,
        local_dir=result_dir,
        num_samples=ntrials,
        checkpoint_at_end=True,
        resources_per_trial={'cpu': nthreads, 'gpu': 0.25 if cuda else 0},
        stop={
            'training_iteration': 1 if smoke_test else 99999,
            'negative_loss': -1e-8
        },
        config=config,
    )
    return experiment


def init_ray(start_local_ray):
    redis_address_path = Path('../config/redis_address')
    if redis_address_path.exists():
        address = redis_address_path.read_text().strip()
        print(f"Connecting to Ray at {address}", flush=True)
        ray.init(address=address, include_dashboard=False)
        return

    if not start_local_ray:
        raise RuntimeError(
            "No ../config/redis_address file found, and local Ray startup is disabled. "
            "Create ../config/redis_address for an existing Ray cluster, or run with "
            "start_local_ray=True to try starting Ray locally."
        )

    print("Starting local Ray runtime", flush=True)
    ray.init(include_dashboard=False)


def resolve_config(config):
    resolved = {}
    spec = SimpleNamespace(config=resolved)
    for key, value in config.items():
        if isinstance(value, Domain):
            resolved[key] = value.sample(spec)
        else:
            resolved[key] = value
    return resolved


def train_serial_trial(config, trial_index, max_iterations, stop_loss):
    trial_start_time = time.time()
    print(
        f"Starting serial trial {trial_index}: "
        f"lr={config['lr']:.6e}, seed={config['seed']}, "
        f"max_iterations={max_iterations}",
        flush=True,
    )
    trainable = TrainableBP.__new__(TrainableBP)
    trainable._setup(config)
    result = None
    for iteration in range(max_iterations):
        trainable._iteration = iteration
        result = trainable._train()
        result['training_iteration'] = iteration + 1
        loss = result['mean_loss']
        print(
            f"Serial trial {trial_index}: iteration {iteration + 1}/{max_iterations}, "
            f"loss={loss:.6e}",
            flush=True,
        )
        if result['negative_loss'] >= stop_loss:
            print(
                f"Serial trial {trial_index}: reached stop loss after "
                f"{iteration + 1} iterations",
                flush=True,
            )
            break
    print(
        f"Finished serial trial {trial_index}: "
        f"final_loss={result['mean_loss']:.6e}, "
        f"elapsed={time.time() - trial_start_time:.1f}s",
        flush=True,
    )
    return SimpleNamespace(config=config, last_result=result, trainable=trainable)


def run_serial_experiment(experiment):
    max_iterations = experiment.spec['stop'].get('training_iteration', 1)
    stop_loss = experiment.spec['stop'].get('negative_loss', float('inf'))
    trials = []
    for trial_index in range(1, experiment.spec['num_samples'] + 1):
        config = resolve_config(experiment.spec['config'])
        trial = train_serial_trial(config, trial_index, max_iterations, stop_loss)
        trials.append(trial)
        print(
            f"Completed serial trial {trial_index}/{experiment.spec['num_samples']}",
            flush=True,
        )
    return trials


def polish_serial_trials(sorted_trials, cuda):
    polished_losses = []
    for i, trial in enumerate(sorted_trials, start=1):
        print(f"Polishing {i}/{len(sorted_trials)} trials with L-BFGS", flush=True)
        loss = trial.trainable.polish(N_LBFGS_STEPS, save_to_self_model=True)
        trial.trainable.model.apply(
            lambda m: m.round_to_perm() if isinstance(m, Butterfly) else None
        )
        loss = trial.trainable.loss().item()
        polished_losses.append(loss)
    return polished_losses


@ex.automain
def run(model, target, size, result_dir, nmaxepochs, nthreads, cuda, start_local_ray, b):
    experiment = transform_experiment()
    print(
        f"Starting {experiment.name}: model={model}, target={target}, size={size}, "
        f"max_epochs={nmaxepochs}, result_dir={result_dir}",
        flush=True,
    )
    # We'll use multiple processes so disable MKL multithreading
    os.environ['MKL_NUM_THREADS'] = str(nthreads)
    torch.set_num_threads(nthreads)
    use_ray = Path('../config/redis_address').exists() or start_local_ray
    if use_ray:
        init_ray(start_local_ray)
        ahb = AsyncHyperBandScheduler(reward_attr='negative_loss', max_t=nmaxepochs)
        print("Running Ray Tune trials", flush=True)
        trials = tune_run(experiment, scheduler=ahb, raise_on_failed_trial=False, queue_trials=True, early_stop_all_trials=True)
        print(f"Ray Tune returned {len(trials)} trials", flush=True)
    else:
        print("Running serial local trials because no Ray cluster is configured", flush=True)
        trials = run_serial_experiment(experiment)
        print(f"Serial runner returned {len(trials)} trials", flush=True)
    trials = [trial for trial in trials if trial.last_result is not None]
    print(f"{len(trials)} trials have results", flush=True)
    losses = [-trial.last_result.get('negative_loss', float('-inf')) for trial in trials]
    nparameters = trials[0].last_result['nparameters']
    niterations = trials[0].last_result['training_iteration']
    print(f"Best training loss before polish: {min(losses):.6e}", flush=True)
    print(np.array(losses))

    # Polish solutions with L-BFGS
    sorted_trials = sorted(trials, key=lambda trial: -trial.last_result.get('negative_loss', float('-inf')))
    n_trials = min(N_TRIALS_TO_POLISH, len(trials))
    sorted_trials = sorted_trials[:n_trials]
    if use_ray:
        polish_fn = ray.remote(num_gpus=0.25 if cuda else 0)(polish)
        print(f"Polishing top {n_trials} trials with L-BFGS", flush=True)
        polish_refs = [polish_fn.remote(trial) for trial in sorted_trials]
        pending_polish_refs = list(polish_refs)
        polished_losses_by_ref = {}
        completed = 0
        while pending_polish_refs:
            done_refs, pending_polish_refs = ray.wait(pending_polish_refs, num_returns=1)
            polished_losses_by_ref[done_refs[0]] = ray.get(done_refs[0])
            completed += 1
            print(f"Polished {completed}/{n_trials} trials", flush=True)
        polished_losses = [polished_losses_by_ref[ref] for ref in polish_refs]
    else:
        polished_losses = polish_serial_trials(sorted_trials, cuda)
    for i in range(n_trials):
        sorted_trials[i].last_result['polished_negative_loss'] = -polished_losses[i]
    sorted_polished_trials = sorted(sorted_trials, key=lambda trial: -trial.last_result['polished_negative_loss'])
    print(
        f"Best polished loss: {-sorted_polished_trials[0].last_result['polished_negative_loss']:.6e}",
        flush=True,
    )
    print(np.array([-trial.last_result['negative_loss'] for trial in sorted_polished_trials]))
    print(np.array([-trial.last_result['polished_negative_loss'] for trial in sorted_polished_trials]))
    # print(np.sort(losses)[:N_TRIALS_TO_POLISH])
    # print(np.sort(polished_losses))

    checkpoint_path = Path(result_dir) / experiment.name
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path /= 'trial.pkl'
    print(f"Writing trial checkpoint to {checkpoint_path}", flush=True)
    with checkpoint_path.open('wb') as f:
        pickle.dump(trials, f)

    ex.add_artifact(str(checkpoint_path))
    if not min(losses + polished_losses) == -sorted_polished_trials[0].last_result['polished_negative_loss']:
        print("BEST LOSS", min(losses + polished_losses), "BEST POLISHED", -sorted_polished_trials[0].last_result['polished_negative_loss'])
    return size, target, model, b, nparameters, niterations, -sorted_polished_trials[0].last_result['polished_negative_loss']
