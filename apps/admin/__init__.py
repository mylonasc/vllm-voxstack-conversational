"""VoxStack admin service.

The admin service is a deliberately small FastAPI application that:

* serves a static dashboard,
* aggregates state from the vLLM supervisor and vLLM's Prometheus metrics,
* exposes a model catalog suited to this gateway,
* forwards load/unload/restart requests to the supervisor.

It has no GPU access and no Docker socket.  The supervisor runs inside the
vLLM container and owns the ``vllm serve`` child process.
"""

__version__ = "0.2.0"
