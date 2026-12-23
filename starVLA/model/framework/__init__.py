"""Framework factory for QwenOFT."""


def build_framework(cfg):
    name = getattr(cfg.framework, "name", None) or cfg.framework.framework_py
    if name != "QwenOFT":
        raise NotImplementedError(f"Framework {name!r} is not implemented.")
    from starVLA.model.framework.QwenOFT import Qwenvl_OFT

    return Qwenvl_OFT(cfg)


__all__ = ["build_framework"]
