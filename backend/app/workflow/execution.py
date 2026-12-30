"""Isolate mutable agent configuration while sharing cancellation and run locks."""

from copy import copy
from functools import wraps


def isolated_execution(method):
    @wraps(method)
    def execute(self, *args, **kwargs):
        worker = copy(self)
        for name in (
            "candidate_process_agent",
            "candidate_repair_agent",
            "process_selection_agent",
            "blueprint_agent",
            "sql_generation_agent",
            "validation_repair_agent",
        ):
            agent = copy(getattr(self, name))
            agent.last_trace = None
            setattr(worker, name, agent)
        return method(worker, *args, **kwargs)

    return execute
