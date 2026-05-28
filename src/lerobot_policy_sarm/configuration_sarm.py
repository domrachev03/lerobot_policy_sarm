#!/usr/bin/env python

# Copyright 2025 Qianzhong Chen, Justin Yu, Mac Schwager, Pieter Abbeel, Yide Shentu, Philipp Wu
# and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
SARM: Stage-Aware Reward Modeling for Long Horizon Robot Manipulation.
Paper: https://arxiv.org/abs/2509.25358
"""

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE


@PreTrainedConfig.register_subclass("sarm_ext")
@dataclass
class SARMConfig(PreTrainedConfig):
    """Configuration class for SARM (Stage-Aware Reward Modeling).

    Supports three annotation modes:

    1. single_stage (default): No annotations needed. Uses the episode's task description
       as a single stage covering the entire episode.

    2. dense_only: Uses dense (fine-grained) annotations from VLM, with an auto-generated
       single sparse "task" stage covering the full episode. The dense head learns detailed
       subtask progression while sparse provides overall task completion.

    3. dual: Full dual-head mode with both sparse (high-level) and dense (fine-grained)
       annotations from VLM. Both heads are trained on their respective annotations.

    The annotation_mode determines how sparse_temporal_proportions and dense_temporal_proportions
    are loaded/generated during model initialization.
    """

    annotation_mode: str = "single_stage"  # "single_stage", "dense_only", or "dual"
    n_obs_steps: int = 8  # Number of observation history steps
    frame_gap: int = 30  # Frame gap between frames (at 30 fps = 1 second)
    max_rewind_steps: int = 4  # Maximum rewind steps for temporal augmentation

    # Total frames = 1 + n_obs_steps + max_rewind_steps (computed in property)
    # During training with rewind: [obs_frames] + [rewind_frames]
    # During inference: [obs_frames] only

    # Architecture params
    image_dim: int = 512
    text_dim: int = 512
    clip_model_name: str = "openai/clip-vit-base-patch32"
    hidden_dim: int = 768
    num_heads: int = 12
    num_layers: int = 8
    max_state_dim: int = 32
    drop_n_last_frames: int = 1
    batch_size: int = 64
    clip_batch_size: int = 64
    dropout: float = 0.1
    stage_loss_weight: float = 1.0  # Multiplied onto stage CE loss in the total loss.
    progress_loss_weight: float = 1.0  # Multiplied onto MSE progress (subtask) loss.
    peak_lr: float = 5e-5  # Override peak learning rate for cosine schedule.
    decay_lr: float = 5e-6  # Override end LR.
    num_warmup_steps: int = 500
    num_decay_steps: int = 50000  # Total scheduler horizon (for cosine fit).
    grad_clip_norm: float = 10.0  # Optimizer grad clip norm. Lower for unfrozen DINOv2.
    gt_stage_ratio: float = 0.75  # Teacher-forcing rate. Lower = harder for stage_model to skip.
    # Optional per-stage class weights for the stage CE loss.
    # Length must equal the number of stages of each scheme used (sparse / dense
    # share the list when `dual` mode and lengths match).
    # If None: standard unweighted CE.
    # If "inverse_freq": auto-compute from temporal_proportions at init.
    stage_class_weights: list | str | None = None

    rewind_probability: float = 0.8
    language_perturbation_probability: float = 0.2
    use_causal_mask: bool = True  # M2: paper uses bidirectional aggregator
    mlp_heads: bool = False  # M3: paper uses 2-layer MLP hidden=512 instead of 1-layer Linear
    disable_state: bool = False  # If True, zero proprio state (forces vision-only learning)
    epstart_anchor: bool = False  # M4: paper anchors token[0] to literal ep_start, then 8 forward at gap
    freeze_clip: bool = True  # If False, fine-tune CLIP end-to-end (skips cache, enables grad in encode)
    clip_lr: float = 5e-7  # Separate LR for CLIP backbone when freeze_clip=False
    # Vision backbone selector. "clip" (default, paper) uses CLIP-ViT-B/32 via
    # CLIPModel.get_image_features. "dinov2" uses facebook/dinov2-base via
    # Dinov2Model + CLS-token pooling. DINOv2 has no text encoder — when this
    # is set, ``use_text`` is force-False and text_features are not generated
    # by the processor nor consumed by the model.
    vision_backbone: str = "clip"  # "clip" | "dinov2"
    dinov2_model_name: str = "facebook/dinov2-base"
    vis_emb_dim_override: int | None = None  # Override visual embed dim (auto for known backbones)
    # When False, drop the language-conditioning stream entirely (no text
    # projection, no text_features in observation, fusion MLP shrinks by one
    # d_model slot). Required for DINOv2 (no text encoder).
    use_text: bool = True
    stage_balanced_sampling: bool = False  # If True, train uses WeightedRandomSampler so each stage equally represented
    # Anti-shortcut augmentations
    state_noise_std: float = 0.0  # Gaussian noise stddev added to proprio state during training
    time_warp_prob: float = 0.0  # Probability of time-warping frame_gap during training (per sample)
    time_warp_min: float = 0.5  # Min frame_gap multiplier
    time_warp_max: float = 1.5  # Max frame_gap multiplier

    # Sparse annotations (high-level stages)
    num_sparse_stages: int = 1
    sparse_subtask_names: list | None = None
    sparse_temporal_proportions: list | None = None

    # Dense annotations (fine-grained stages)
    num_dense_stages: int | None = None
    dense_subtask_names: list | None = None
    dense_temporal_proportions: list | None = None

    pretrained_model_path: str | None = None
    device: str | None = None
    image_key: str = OBS_IMAGES + ".top"  # Single-cam back-compat key
    image_keys: list[str] | None = None  # Multi-cam list; if set, overrides image_key
    state_key: str = OBS_STATE

    # Populated by the processor (video_features, state_features, text_features)
    input_features: dict = field(default_factory=lambda: {})

    # Output features (updated in __post_init__)
    output_features: dict = field(
        default_factory=lambda: {
            "stage": PolicyFeature(shape=(9, 5), type=FeatureType.REWARD),
            "progress": PolicyFeature(shape=(9, 1), type=FeatureType.REWARD),
        }
    )

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "LANGUAGE": NormalizationMode.IDENTITY,
            "REWARD": NormalizationMode.IDENTITY,
        }
    )

    def __post_init__(self):
        super().__post_init__()

        if self.annotation_mode not in ["single_stage", "dense_only", "dual"]:
            raise ValueError(
                f"annotation_mode must be 'single_stage', 'dense_only', or 'dual', got {self.annotation_mode}"
            )

        if self.annotation_mode == "single_stage":
            # Use task description as stage name, full episode as one stage
            self.num_sparse_stages = 1
            self.sparse_subtask_names = ["task"]
            self.sparse_temporal_proportions = [1.0]
            self.num_dense_stages = None
            self.dense_subtask_names = None
            self.dense_temporal_proportions = None

        elif self.annotation_mode == "dense_only":
            self.num_sparse_stages = 1
            self.sparse_subtask_names = ["task"]
            self.sparse_temporal_proportions = [1.0]

        self.input_features = {}
        self.output_features = {}

        for k in self.effective_image_keys:
            self.input_features[k] = PolicyFeature(shape=(480, 640, 3), type=FeatureType.VISUAL)

        self.input_features[self.state_key] = PolicyFeature(
            shape=(self.max_state_dim,),
            type=FeatureType.STATE,
        )

        # Update output features based on annotation_mode
        if self.annotation_mode in ["dense_only", "dual"]:
            self.output_features["sparse_stage"] = PolicyFeature(
                shape=(self.num_frames, self.num_sparse_stages), type=FeatureType.REWARD
            )
            self.output_features["sparse_progress"] = PolicyFeature(
                shape=(self.num_frames, 1), type=FeatureType.REWARD
            )
            dense_stages = self.num_dense_stages or self.num_sparse_stages
            self.output_features["dense_stage"] = PolicyFeature(
                shape=(self.num_frames, dense_stages), type=FeatureType.REWARD
            )
            self.output_features["dense_progress"] = PolicyFeature(
                shape=(self.num_frames, 1), type=FeatureType.REWARD
            )
        else:
            self.output_features["sparse_stage"] = PolicyFeature(
                shape=(self.num_frames, self.num_sparse_stages), type=FeatureType.REWARD
            )
            self.output_features["sparse_progress"] = PolicyFeature(
                shape=(self.num_frames, 1), type=FeatureType.REWARD
            )

        if self.max_rewind_steps >= self.n_obs_steps:
            raise ValueError(
                f"max_rewind_steps ({self.max_rewind_steps}) must be less than n_obs_steps ({self.n_obs_steps})"
            )
        if self.num_sparse_stages < 1:
            raise ValueError(f"num_sparse_stages must be at least 1, got {self.num_sparse_stages}")
        if (
            self.annotation_mode in ["dense_only", "dual"]
            and self.num_dense_stages is not None
            and self.num_dense_stages < 2
        ):
            raise ValueError(f"num_dense_stages must be at least 2, got {self.num_dense_stages}")

    def get_optimizer_preset(self) -> AdamWConfig:
        """Get default optimizer configuration for SARM training."""
        return AdamWConfig(
            lr=5e-5,
            weight_decay=1e-3,
            betas=(0.9, 0.999),
            eps=1e-8,
            grad_clip_norm=float(self.grad_clip_norm),
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        """Get default learning rate scheduler configuration."""
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=float(self.peak_lr),
            decay_lr=float(self.decay_lr),
            num_warmup_steps=int(self.num_warmup_steps),
            num_decay_steps=int(self.num_decay_steps),
        )

    def validate_features(self) -> None:
        pass

    @property
    def effective_image_keys(self) -> list[str]:
        """Resolved image keys. Uses `image_keys` if set, else [image_key]."""
        return list(self.image_keys) if self.image_keys else [self.image_key]

    @property
    def num_cameras(self) -> int:
        return len(self.effective_image_keys)

    @property
    def uses_dual_heads(self) -> bool:
        """Whether the model uses dual heads (dense_only or dual annotation modes)."""
        return self.annotation_mode in ["dense_only", "dual"]

    @property
    def num_frames(self) -> int:
        """Total number of frames in sequence.

        For training: 1 + n_obs_steps + max_rewind_steps
        The sequence is: [obs_frames (n_obs_steps + 1)] + [rewind_frames (max_rewind_steps)]
        """
        return 1 + self.n_obs_steps + self.max_rewind_steps

    @property
    def max_length(self) -> int:
        return self.num_frames

    @property
    def observation_delta_indices(self) -> list[int]:
        """Frame sampling deltas relative to current frame.

        Default (bidirectional centered): [-4*gap, -3*gap, ..., 0, ..., +4*gap] for n_obs=8.
        epstart_anchor mode (paper-style): [-INF, 0, gap, 2*gap, ..., 7*gap] — first slot
          clamps to episode start (LeRobotDataset clamps frame_idx to ep boundaries),
          remaining 8 frames sweep forward from current at frame_gap stride.
        """
        if self.epstart_anchor:
            # Sentinel -10^6 clamps to ep_start via dataset boundary clamping.
            obs_deltas = [-1_000_000] + [self.frame_gap * i for i in range(self.n_obs_steps)]
        else:
            half_steps = self.n_obs_steps // 2
            past_deltas = [-self.frame_gap * i for i in range(half_steps, 0, -1)]
            future_deltas = [self.frame_gap * i for i in range(1, half_steps + 1)]
            obs_deltas = past_deltas + [0] + future_deltas

        # Rewind placeholders
        rewind_deltas = [-self.frame_gap * (i + 1) for i in range(self.max_rewind_steps)]

        return obs_deltas + rewind_deltas

    @property
    def action_delta_indices(self) -> None:
        """SARM is a reward model, not an action policy."""
        return None

    @property
    def reward_delta_indices(self) -> None:
        return None
