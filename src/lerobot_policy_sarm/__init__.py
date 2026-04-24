"""SARM — LeRobot policy plugin (ext fork).

Auto-discovered via ``lerobot_policy_`` prefix scan. Policy type key: ``sarm_ext``.
"""

try:
    import lerobot  # noqa: F401
except ImportError as e:
    raise ImportError(
        "lerobot_policy_sarm requires lerobot. Install with: pip install lerobot"
    ) from e

from lerobot_policy_sarm.configuration_sarm import SARMConfig
from lerobot_policy_sarm.modeling_sarm import SARMRewardModel
from lerobot_policy_sarm.processor_sarm import (
    SARMEncodingProcessorStep,
    make_sarm_ext_pre_post_processors,
)

__all__ = [
    "SARMConfig",
    "SARMRewardModel",
    "SARMEncodingProcessorStep",
    "make_sarm_ext_pre_post_processors",
]
