# RC

PyTorch implementation of **Return-Critic: Bridging Goal Discrepancy for Efficient Visual Reinforcement Learning**.

RC is an auxiliary framework for pixel-based reinforcement learning. It adds an episode-level return prediction task: sampled state-action tokens from an episode are encoded by the shared visual encoder, processed by a lightweight Longformer, and used to predict the episode return. The CLS attention scores are normalized into key targets and used for key-score prioritized critic updates.

This repository contains the method implementation, training code, and a static project page under `docs/`. Local IDE files, cache files, result curves, archives, and logs are intentionally excluded.

## Links

- Project page: `https://luruyi0403-bot.github.io/Return-Critic/`
- Paper: [`docs/assets/Return-Critic.pdf`](docs/assets/Return-Critic.pdf)
- Code: `https://github.com/luruyi0403-bot/Return-Critic`

To publish the project page, enable GitHub Pages for this repository and select the `docs/` folder on the `main` branch.

## Structure

```text
cfgs/                 Hydra configs for DMControl tasks and RC hyperparameters
longformer/           Lightweight Longformer implementation used by RC
dmc.py                DeepMind Control Suite wrappers
RC.py                 RC agent with auxiliary return learning
replay_buffer.py      Standard and auxiliary sequence replay loaders
train.py              Main training entrypoint
logger.py             CSV and TensorBoard logging
video.py              Optional evaluation and train video recording
```

## Installation

Install MuJoCo/DeepMind Control rendering dependencies first:

```bash
sudo apt update
sudo apt install libosmesa6-dev libgl1-mesa-glx libglfw3
```

Create the conda environment:

```bash
conda env create -f conda_env.yml
conda activate rc
```

For headless GPU rendering, the training scripts default to EGL:

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

## Training

Run a default DMControl task:

```bash
python train.py task@_global_=walker_run
```

Run the provided 1M-step example:

```bash
bash scripts/train_walker_run_1m.sh
```

Useful overrides:

```bash
python train.py \
  task@_global_=quadruped_run \
  seed=1 \
  num_train_frames=1000000 \
  save_video=false \
  hydra.run.dir=./exp_local/quadruped_run_seed1
```

Use the lighter auxiliary network for quick checks:

```bash
python train.py --config-name config_light task@_global_=walker_run
```

## Key Configs

RC-specific parameters live under `agent` in `cfgs/config.yaml`:

```yaml
agent:
  frames: 64
  value_pred_lr: 1e-4
  lambda_reg: 1.0
  lambda_cls: 1.0
  lambda_key: 1.0
  key_temperature: 1.0
  key_sample_ratio: 0.25
  aux_update_after_steps: ${num_seed_frames}
  aux_update_every_steps: 1
aux_stride: 6
```

The auxiliary replay loader samples `agent.frames` observations from each episode with stride `aux_stride`. Keep `agent.frames` aligned with the Longformer sequence length.

## Citation

```bibtex
@inproceedings{lu2026returncritic,
  title={Return-Critic: Bridging Goal Discrepancy for Efficient Visual Reinforcement Learning},
  author={Lu, Ruyi and Wang, Xuesong and Zhang, Hengrui and Cheng, Yuhu},
  booktitle={Proceedings of the International Conference on Machine Learning},
  year={2026}
}
```

This implementation builds on the following visual RL codebase:

```bibtex
@article{yarats2021visualcontrol,
  title={Mastering Visual Continuous Control: Improved Data-Augmented Reinforcement Learning},
  author={Yarats, Denis and Fergus, Rob and Lazaric, Alessandro and Pinto, Lerrel},
  journal={arXiv preprint arXiv:2107.09645},
  year={2021}
}
```

## License

The code is released under the MIT license inherited from the base implementation. See `LICENSE`.
