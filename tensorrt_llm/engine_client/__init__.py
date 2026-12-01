# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Top-level ``tensorrt_llm.engine_client`` package.

Optional ``trtllm.serve_engine.v1`` Proto-over-ZMQ modules are loaded lazily via
``__getattr__`` so default serving paths never eagerly import generated protobuf
bindings at startup.
"""

from __future__ import annotations

import importlib
from typing import Any

from .executor import CppExecutorError, GenerationExecutor
from .postproc_worker import PostprocWorker
from .postprocessor_hook import (
    PostProcessorHook,
    PostProcessorHookChunk,
    PostProcessorHookVerdict,
    emit,
    suppress,
    terminate,
)
from .prompt_tail import PromptTailPolicy
from .proxy import GenerationExecutorFrontendProxy, GenerationExecutorProxy
from .result import (
    CompletionOutput,
    DetokenizedGenerationResultBase,
    GenerationResult,
    GenerationResultBase,
    IterationResult,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CapabilityGate": (".capabilities", "CapabilityGate"),
    "ControlMethod": (".transport", "ControlMethod"),
    "DecodedFrame": (".frame_decoder", "DecodedFrame"),
    "DecodedRow": (".frame_decoder", "DecodedRow"),
    "DecodedTokenLogprob": (".frame_decoder", "DecodedTokenLogprob"),
    "EngineCapabilityError": (".interface", "EngineCapabilityError"),
    "EngineClientInterface": (".interface", "EngineClientInterface"),
    "EngineProtocolError": (".interface", "EngineProtocolError"),
    "EngineTransport": (".transport", "EngineTransport"),
    "EngineTransportError": (".interface", "EngineTransportError"),
    "FrameBuilder": (".frame_decoder", "FrameBuilder"),
    "FrontendPostprocPool": (".postproc_pool", "FrontendPostprocPool"),
    "HandoffReleaseTracker": (".handoff", "HandoffReleaseTracker"),
    "PostprocStepVerdict": (".postproc_pool", "PostprocStepVerdict"),
    "ProtoCompletionOutput": (".facade", "ProtoCompletionOutput"),
    "ProtoEngineFacade": (".facade", "ProtoEngineFacade"),
    "ProtoGenerationStream": (".facade", "ProtoGenerationStream"),
    "RequestMapper": (".request_mapper", "RequestMapper"),
    "ZmqEngineTransport": (".transport_zmq", "ZmqEngineTransport"),
    "build_gen_disagg_params": (".handoff", "build_gen_disagg_params"),
    "decode_frame": (".frame_decoder", "decode_frame"),
    "decode_rendezvous_ticket_b64": (".handoff", "decode_rendezvous_ticket_b64"),
    "decode_signed_handoff_b64": (".handoff", "decode_signed_handoff_b64"),
    "decode_tensor_ref": (".frame_decoder", "decode_tensor_ref"),
    "encode_rendezvous_ticket_b64": (".handoff", "encode_rendezvous_ticket_b64"),
    "encode_signed_handoff_b64": (".handoff", "encode_signed_handoff_b64"),
    "encode_tensor_ref": (".frame_decoder", "encode_tensor_ref"),
    "extract_final_metrics": (".postproc_pool", "extract_final_metrics"),
    "extract_handoff_key": (".handoff", "extract_handoff_key"),
    "rebase_request_tensor_refs": (".frame_decoder", "rebase_request_tensor_refs"),
    "select_best_of_outputs": (".postproc_pool", "select_best_of_outputs"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


__all__ = [
    "CapabilityGate",
    "CompletionOutput",
    "ControlMethod",
    "CppExecutorError",
    "DecodedFrame",
    "DecodedRow",
    "DecodedTokenLogprob",
    "DetokenizedGenerationResultBase",
    "EngineCapabilityError",
    "EngineClientInterface",
    "EngineProtocolError",
    "EngineTransport",
    "EngineTransportError",
    "FrameBuilder",
    "FrontendPostprocPool",
    "GenerationExecutor",
    "GenerationExecutorFrontendProxy",
    "GenerationExecutorProxy",
    "GenerationResult",
    "GenerationResultBase",
    "HandoffReleaseTracker",
    "IterationResult",
    "PostProcessorHook",
    "PostProcessorHookChunk",
    "PostProcessorHookVerdict",
    "PostprocStepVerdict",
    "PostprocWorker",
    "PromptTailPolicy",
    "ProtoCompletionOutput",
    "ProtoEngineFacade",
    "ProtoGenerationStream",
    "RequestMapper",
    "ZmqEngineTransport",
    "build_gen_disagg_params",
    "decode_frame",
    "decode_rendezvous_ticket_b64",
    "decode_signed_handoff_b64",
    "decode_tensor_ref",
    "emit",
    "encode_rendezvous_ticket_b64",
    "encode_signed_handoff_b64",
    "encode_tensor_ref",
    "extract_final_metrics",
    "extract_handoff_key",
    "rebase_request_tensor_refs",
    "select_best_of_outputs",
    "suppress",
    "terminate",
]
