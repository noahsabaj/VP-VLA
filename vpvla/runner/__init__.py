"""Pure-Python evaluation orchestrator, server lifecycle manager, worker, and Landlock GPU guard."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .orchestrator import plan_work_items, run_eval, shard_work_items, validate_machine_for_config
    from .servers import ServerEndpoints, ServerManager, ServerSpec, allocate_ports, build_server_plan

__all__ = [
    "ServerEndpoints",
    "ServerManager",
    "ServerSpec",
    "allocate_ports",
    "build_server_plan",
    "plan_work_items",
    "run_eval",
    "shard_work_items",
    "validate_machine_for_config",
]


def __getattr__(name):
    # Loading the orchestrator eagerly also imports gpu_guard, which Python executes a
    # second time when the standalone guard wraps a worker or a model server.
    if name not in __all__:
        raise AttributeError(name)
    module = (
        ".servers" if name.startswith("Server") or name in {"allocate_ports", "build_server_plan"} else ".orchestrator"
    )
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
