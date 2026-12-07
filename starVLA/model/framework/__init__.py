"""Framework factory for QwenOFT and registered starVLA frameworks."""

from starVLA.model.tools import FRAMEWORK_REGISTRY


def build_framework(cfg):
    name = getattr(cfg.framework, "name", None) or cfg.framework.framework_py
    if name == "QwenOFT":
        from starVLA.model.framework.QwenOFT import Qwenvl_OFT

        return Qwenvl_OFT(cfg)
    if name not in FRAMEWORK_REGISTRY._registry:
        raise NotImplementedError(f"Framework {name!r} is not implemented.")
    return FRAMEWORK_REGISTRY[name](cfg)


__all__ = ["FRAMEWORK_REGISTRY", "build_framework"]
