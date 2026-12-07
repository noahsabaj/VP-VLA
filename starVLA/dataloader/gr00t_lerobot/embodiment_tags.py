"""Embodiment tag definitions for Bridge / WidowX datasets."""

from enum import Enum


class EmbodimentTag(Enum):
    OXE_BRIDGE = "oxe_bridge"
    NEW_EMBODIMENT = "new_embodiment"


EMBODIMENT_TAG_MAPPING = {
    EmbodimentTag.OXE_BRIDGE.value: 18,
    EmbodimentTag.NEW_EMBODIMENT.value: 31,
}

ROBOT_TYPE_TO_EMBODIMENT_TAG = {
    "oxe_bridge": EmbodimentTag.OXE_BRIDGE,
}
