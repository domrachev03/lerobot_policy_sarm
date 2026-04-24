# lerobot_policy_sarm

SARM (Stage-Aware Reward Modeling) — ext plugin fork of `lerobot/policies/sarm`.
Paper: https://arxiv.org/abs/2509.25358

Policy type key: `sarm_ext`. Auto-discovered via `lerobot_policy_` prefix.

## Install

```bash
uv pip install -e /home/dom-iva/github.com/orel/lerobot/lerobot_policy_sarm
```

## Train

```bash
lerobot-train --policy.type=sarm_ext \
  --dataset.repo_id=<user>/<dataset> \
  --policy.annotation_mode=dual \
  --policy.image_key=observation.images.wrist
```

## Eval / overlay

```bash
uv run python -m lerobot_policy_sarm.eval_sarm_sim_assemble ...
uv run python -m lerobot_policy_sarm.overlay_sarm_video_sim_assemble ...
```

## Roadmap
- 2-cam input (T3)
- tighter eval metrics (stage≤cur, T5)
- 2-cam training + brainstorm (T6)
