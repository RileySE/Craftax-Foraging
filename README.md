
# ForageWorld
Forageworld is an simulated foraging arena RL task built on top of <a href="https://github.com/MichaelTMatthews/Craftax/">Craftax</a>. It limits the scope of the environment to the first "level" from Craftax and modifies this extensively to enable and encourage open-ended naturalistic foraging behavior. 

<p align="middle">
 
</p>

## Jaxpruner
You will need to install Jaxpruner manually by going to `https://github.com/google-research/jaxpruner`, downloading the repo, and then doing:

```
cd jaxpruner
pip install -e .
```

## ForageWorld Setup
(Note: `pip>=23.0` is required)

Setup is broadly similar to Craftax. Install Jaxpruner as above, then while in the top level `Craftax-Foraging` directory, run:
```
pip install -e .
```
## JAX
The code runs on JAX 0.4.33 and on JAX 0.12.1 (Python >= 3.12; needed for Blackwell GPUs such as the RTX PRO 6000). The tested JAX 0.12.1 environment is pinned in `requirements_py312_jax0121.txt`, which also installs Jaxpruner, so the manual Jaxpruner step above is not needed with it:
```
conda create -y -p <env> python=3.12.16
<env>/bin/python -m pip install -r requirements_py312_jax0121.txt
<env>/bin/python -m pip install --no-deps -e .
```
Runs on different JAX versions are not seed-for-seed reproducible against each other, and checkpoints written under JAX 0.12.1 (NumPy 2) cannot be loaded by a JAX 0.4.33 (NumPy 1) environment.
Note that a GPU with at least 24 GB of memory is required to run the experiments in the paper.

# 📈 Experiments
The following command line runs our baseline configuration (which takes about 36 hours on an H100-equivalent GPU):
```
python forageworld/ppo_rnn.py --no_videos --output_path <path> --wandb_project foraging_baseline --logging_steps_per_viz 32 --aux_coef 0.025 --updates_per_viz 2048 --sparsity 0.9 --max_cows 108
```
To run other configurations, additional command line options may be added, such as:
```
--directional_vision
--map_size 48
--no_memory
--sparse_alg no_prune
```
and so on.
See the command line options in `forageworld/ppo_rnn.py` for more options, and the paper appendix for a description of each option.
Other than the environment features noted to be varied in a given experiment, all other command line options should remain the same.

## Craftax control
`--task craftax` trains on the original Craftax game that Forageworld was forked from, in place of Forageworld (`--task forageworld`, the default), with the same training, logging and checkpointing code:
```
python forageworld/ppo_rnn.py --task craftax --no_videos --output_path <path> --wandb_project craftax_control ...
```
The game is upstream Craftax v1.7.0, vendored in `forageworld/craftax_upstream` with only its import paths changed. `UPSTREAM.md` there lists how it differs from the version Forageworld forked. `forageworld/craftax_task.py` adapts it to the training code. It has Craftax's full 43-action space, so `--task craftax` implies `--full_action_space`. The Forageworld world options (`--map_size`, `--max_cows`, `--predators`, `--reward_function`, `--featureless_world`, `--stripped_world`, `--random_start`, `--directional_vision`) are rejected with it. The network and training options work as for Forageworld, as do `--env_seed` and `--replay_map_seed`.