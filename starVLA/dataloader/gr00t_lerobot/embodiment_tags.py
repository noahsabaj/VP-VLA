"""Embodiment tag definitions for Bridge / WidowX datasets."""

from enum import Enum


class EmbodimentTag(Enum):
    OXE_BRIDGE = "oxe_bridge"
    NEW_EMBODIMENT = "new_embodiment"


ROBOT_TYPE_TO_EMBODIMENT_TAG = {
    "oxe_bridge": EmbodimentTag.OXE_BRIDGE,
}
