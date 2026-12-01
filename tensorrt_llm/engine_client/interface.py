# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frontend <-> Engine client contract interface and protocol exception types.

Intentionally avoids eagerly importing generated protobuf bindings so default serving
paths remain independent of the protobuf runtime minor version.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any, Optional, Protocol, runtime_checkable

# Numeric ErrorCode constants matching trtllm.serve_engine.v1.common.ErrorCode.
_ERR_INVALID_ARGUMENT = 1
_ERR_UNSUPPORTED = 2
_ERR_CONTEXT_TOO_LONG = 3
_ERR_DUPLICATE_HANDLE = 4
_ERR_OVERLOADED = 5
_ERR_DRAINING = 6
_ERR_LORA_NOT_LOADED = 7
_ERR_LORA_CONFLICT = 8
_ERR_LORA_LOAD_FAILED = 9
_ERR_ENGINE_DEAD = 10
_ERR_SLOW_CONSUMER = 11
_ERR_BLOB_UNAVAILABLE = 12
_ERR_INTERNAL = 13
_ERR_DISAGG_UNAVAILABLE = 100
_ERR_PHASE_NOT_SUPPORTED = 101
_ERR_HANDOFF_INVALID = 102
_ERR_UNSUPPORTED_IN_DISAGG = 103
_ERR_ALREADY_EXISTS = 104
_ERR_PEER_INCOMPATIBLE = 105
_ERR_HANDOFF_NOT_FOUND = 106
_ERR_PEER_UNREACHABLE = 107
_ERR_KV_TRANSFER_FAILED = 108
_ERR_KV_TRANSFER_TIMEOUT = 109

# Canonical HTTP status code mapping per trtllm/serve_engine/v1/common.proto.
ERROR_CODE_TO_HTTP_STATUS: dict[int, int] = {
    _ERR_INVALID_ARGUMENT: 400,
    _ERR_UNSUPPORTED: 400,
    _ERR_CONTEXT_TOO_LONG: 400,
    _ERR_DUPLICATE_HANDLE: 500,
    _ERR_OVERLOADED: 503,
    _ERR_DRAINING: 503,
    _ERR_LORA_NOT_LOADED: 400,
    _ERR_LORA_CONFLICT: 400,
    _ERR_LORA_LOAD_FAILED: 400,
    _ERR_ENGINE_DEAD: 503,
    _ERR_SLOW_CONSUMER: 503,
    _ERR_BLOB_UNAVAILABLE: 400,
    _ERR_INTERNAL: 500,
    _ERR_DISAGG_UNAVAILABLE: 503,
    _ERR_PHASE_NOT_SUPPORTED: 400,
    _ERR_HANDOFF_INVALID: 400,
    _ERR_UNSUPPORTED_IN_DISAGG: 400,
    _ERR_ALREADY_EXISTS: 409,
    _ERR_PEER_INCOMPATIBLE: 500,
    _ERR_HANDOFF_NOT_FOUND: 503,
    _ERR_PEER_UNREACHABLE: 503,
    _ERR_KV_TRANSFER_FAILED: 503,
    _ERR_KV_TRANSFER_TIMEOUT: 504,
}


class EngineProtocolError(RuntimeError):
    """Structured error raised from protocol validation, SubmitAck, or Frame ErrorInfo."""

    def __init__(
        self,
        message: str,
        *,
        code: int = _ERR_INTERNAL,
        field: Optional[str] = None,
        retry_scope: int = 0,
        engine_fatal: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = int(code)
        self.field = field
        self.retry_scope = int(retry_scope)
        self.engine_fatal = bool(engine_fatal)

    @property
    def http_status(self) -> int:
        return ERROR_CODE_TO_HTTP_STATUS.get(self.code, 500)

    @classmethod
    def from_proto(cls, err: Any) -> "EngineProtocolError":
        field = err.field if err.HasField("field") else None
        return cls(
            err.message or f"Engine error code {err.code}",
            code=err.code,
            field=field,
            retry_scope=err.retry_scope,
            engine_fatal=err.engine_fatal,
        )


class EngineCapabilityError(EngineProtocolError):
    """Raised synchronously on the frontend when a request violates engine Capabilities."""

    def __init__(
        self,
        message: str,
        *,
        field: Optional[str] = None,
        code: int = _ERR_UNSUPPORTED,
    ) -> None:
        super().__init__(message, code=code, field=field)


class EngineTransportError(EngineProtocolError):
    """Raised when the underlying transport (ZMQ or gRPC) fails or closes unexpectedly."""

    def __init__(self, message: str, *, engine_fatal: bool = True) -> None:
        super().__init__(
            message,
            code=_ERR_ENGINE_DEAD,
            engine_fatal=engine_fatal,
        )


@runtime_checkable
class EngineClientInterface(Protocol):
    """Minimal frontend-to-engine facade consumed by ``tensorrt_llm/serve/``."""

    tokenizer: Any
    args: Any

    def generate_async(
        self,
        inputs: Any,
        sampling_params: Any = None,
        lora_request: Any = None,
        prompt_adapter_request: Any = None,
        streaming: bool = False,
        kv_cache_retention_config: Any = None,
        disaggregated_params: Any = None,
        trace_headers: Optional[Mapping[str, str]] = None,
        _postproc_params: Any = None,
        scheduling_params: Any = None,
        conversation_params: Any = None,
        cache_salt: Optional[str] = None,
        priority: float = 0.5,
        kv_hints: Any = None,
    ) -> Any: ...

    def check_health(self) -> bool: ...

    def get_stats(self, timeout: Optional[float] = 2) -> list[dict[str, Any]]: ...

    def get_stats_async(self, timeout: Optional[float] = None) -> AsyncIterator[dict[str, Any]]: ...

    def get_kv_cache_events_async(
        self, timeout: Optional[float] = 2
    ) -> AsyncIterator[dict[str, Any]]: ...

    def get_data_transceiver_state(self) -> Optional[bytes]: ...

    def start_profile(
        self,
        output_dir: Optional[str] = None,
        num_steps: Optional[int] = None,
        start_step: int = 0,
        activities: Optional[list[str]] = None,
    ) -> None: ...

    def stop_profile(self) -> None: ...

    def shutdown(self) -> None: ...


__all__ = [
    "ERROR_CODE_TO_HTTP_STATUS",
    "EngineCapabilityError",
    "EngineClientInterface",
    "EngineProtocolError",
    "EngineTransportError",
]
