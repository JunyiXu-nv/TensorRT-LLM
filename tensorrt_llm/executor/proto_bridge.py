# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Thin, opt-in rank-0 ZMQ bridge speaking ``trtllm.serve_engine.v1`` over ``BaseWorker``.

Activated only when ``TRTLLM_ENGINE_PROTOCOL=v1_zmq`` is set. Keeps the default pickled
executor path untouched and is designed to be replaced cleanly once the native Proto
engine lands.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import queue
import struct
import threading
import time
import uuid
from typing import Any, Optional

import numpy as np
import zmq
from google.protobuf.message import DecodeError

from tensorrt_llm.contracts.serve_engine.v1 import (
    PROTOCOL_MAJOR,
    PROTOCOL_MINOR,
    capabilities_pb2,
    common_pb2,
    control_pb2,
    disagg_pb2,
    output_pb2,
    request_pb2,
    session_pb2,
)
from tensorrt_llm.contracts.serve_engine.v1.zmq_wire import (
    CONTROL_REQUEST_TYPES,
    ControlMethod,
    WireFramingError,
    pack_control_frames,
    pack_session_frames,
    unpack_control_frames,
    unpack_session_frames,
)
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from tensorrt_llm.logger import logger
from tensorrt_llm.sampling_params import GuidedDecodingParams, SamplingParams
from tensorrt_llm.scheduling_params import SchedulingParams

from .request import GenerationRequest, LoRARequest

PROTO_ZMQ_ENV = "TRTLLM_ENGINE_PROTOCOL"
PROTO_ZMQ_VALUE = "v1_zmq"
DISAGG_HANDOFF_KEY_ENV = "TRTLLM_DISAGG_HANDOFF_KEY_HEX"
_NO_REPLACE_SENTINEL = 0xFFFFFFFF
_NO_EXTRA_SENTINEL = 0xFFFFFFFF
_BRIDGE_CLIENT_ID_OFFSET = 1 << 40
_DEFAULT_SESSION_HWM = 2048
_DEFAULT_CONTROL_HWM = 256
_MAX_ROWS_PER_FRAME = 256
_MAX_INFLIGHT_PER_SESSION = 4096
_HANDOFF_HMAC_DOMAIN = b"trtllm.serve_engine.v1.SignedHandoff\x00"


def is_proto_zmq_enabled() -> bool:
    return os.getenv(PROTO_ZMQ_ENV, "").strip().lower() == PROTO_ZMQ_VALUE


def _compute_handoff_mac(key: bytes, key_id: str, handoff_bytes: bytes) -> bytes:
    key_id_b = key_id.encode("utf-8")
    mac = hmac.new(key, digestmod=hashlib.sha256)
    mac.update(_HANDOFF_HMAC_DOMAIN)
    mac.update(struct.pack("<I", len(key_id_b)))
    mac.update(key_id_b)
    mac.update(handoff_bytes)
    return mac.digest()


def _compute_request_digest(prompt_tokens: list[int], max_tokens: Optional[int]) -> bytes:
    h = hashlib.sha256()
    h.update(struct.pack("<II", 1, len(prompt_tokens)))
    if prompt_tokens:
        h.update(np.asarray(prompt_tokens, dtype="<i4").tobytes())
    h.update(struct.pack("<q", -1 if max_tokens is None else int(max_tokens)))
    return h.digest()


def _map_native_finish_reason(native_reason: Any, *, is_final: bool) -> int:
    if native_reason is None:
        return (
            common_pb2.FINISH_REASON_END_ID if is_final else common_pb2.FINISH_REASON_NOT_FINISHED
        )
    name = str(getattr(native_reason, "name", native_reason)).upper()
    if "NOT_FINISHED" in name or name == "0":
        return common_pb2.FINISH_REASON_NOT_FINISHED
    if "END_ID" in name or "EOS" in name or name == "1":
        return common_pb2.FINISH_REASON_END_ID
    if "STOP_WORDS" in name or "STOP_SEQUENCE" in name or name == "2":
        return common_pb2.FINISH_REASON_STOP_SEQUENCE
    if "LENGTH" in name or name == "3":
        return common_pb2.FINISH_REASON_LENGTH
    if "TIMED_OUT" in name or "TIMEOUT" in name or name == "4":
        return common_pb2.FINISH_REASON_TIMED_OUT
    if "CANCELLED" in name or "ABORT" in name or name == "5":
        return common_pb2.FINISH_REASON_CANCELLED
    return common_pb2.FINISH_REASON_END_ID if is_final else common_pb2.FINISH_REASON_NOT_FINISHED


def _pack_columnar_frame(
    *,
    frame_seq: int,
    iter_num: int,
    rows: list[dict[str, Any]],
    acks: list[common_pb2.SubmitAck],
) -> output_pb2.Frame:
    n_rows = len(rows)
    frame = output_pb2.Frame(
        frame_seq=frame_seq,
        iter_first=iter_num,
        iter_last=iter_num,
        emit_time_ns=time.monotonic_ns(),
        n_rows=n_rows,
    )
    if acks:
        frame.acks.extend(acks)
    if n_rows == 0:
        return frame

    handles: list[int] = []
    seqs: list[int] = []
    offsets: list[int] = [0]
    tokens: list[int] = []
    finishes: list[int] = []
    flags_col: list[int] = []
    stop_indices: list[int] = []
    replace_froms: list[int] = []
    cum_lps: list[float] = []
    cached_col: list[int] = []
    extra_indices: list[int] = []
    extras: list[output_pb2.RowExtra] = []
    has_any_lp = False
    lp_sampled: list[float] = []
    lp_rank: list[int] = []
    lp_topk_off: list[int] = [0]
    lp_topk_ids: list[int] = []
    lp_topk_lps: list[float] = []

    for r in rows:
        handles.append(int(r["handle"]))
        seqs.append(int(r.get("seq", 0)))
        toks = [int(t) for t in r.get("tokens", ())]
        tokens.extend(toks)
        offsets.append(len(tokens))
        finishes.append(int(r.get("finish", common_pb2.FINISH_REASON_NOT_FINISHED)))
        rf = int(r.get("row_flags", 0))
        extra = r.get("extra")
        if extra is not None:
            rf |= common_pb2.ROW_FLAG_HAS_EXTRA
            extra_indices.append(len(extras))
            extras.append(extra)
        else:
            extra_indices.append(_NO_EXTRA_SENTINEL)
        flags_col.append(rf)
        stop_indices.append(int(r.get("stop_index", -1)))
        replace_froms.append(int(r.get("replace_from", _NO_REPLACE_SENTINEL)))
        clp = r.get("cum_logprob")
        cum_lps.append(math.nan if clp is None else float(clp))
        cached_col.append(int(r.get("cached_tokens", 0)))

        row_lps = r.get("logprobs")
        if row_lps and len(row_lps) == len(toks):
            has_any_lp = True
            for lp_dict, tok in zip(row_lps, toks):
                if isinstance(lp_dict, dict):
                    sampled_entry = lp_dict.get(tok)
                    lp_sampled.append(
                        float(sampled_entry.logprob) if sampled_entry is not None else math.nan
                    )
                    lp_rank.append(int(sampled_entry.rank or 0) if sampled_entry is not None else 0)
                    for cid, cval in lp_dict.items():
                        lp_topk_ids.append(int(cid))
                        lp_topk_lps.append(float(cval.logprob))
                    lp_topk_off.append(len(lp_topk_ids))
                else:
                    lp_sampled.append(float(lp_dict))
                    lp_rank.append(0)
                    lp_topk_off.append(len(lp_topk_ids))
        else:
            for _ in toks:
                lp_sampled.append(math.nan)
                lp_rank.append(0)
                lp_topk_off.append(len(lp_topk_ids))

    frame.handle = np.asarray(handles, dtype="<u8").tobytes()
    if any(s != 0 for s in seqs):
        frame.seq = np.asarray(seqs, dtype="<u4").tobytes()
    frame.token_offsets = np.asarray(offsets, dtype="<u4").tobytes()
    if tokens:
        frame.tokens = np.asarray(tokens, dtype="<i4").tobytes()
    frame.finish = np.asarray(finishes, dtype="<u1").tobytes()
    frame.row_flags = np.asarray(flags_col, dtype="<u2").tobytes()
    if any(s != -1 for s in stop_indices):
        frame.stop_index = np.asarray(stop_indices, dtype="<i4").tobytes()
    if any(rf != _NO_REPLACE_SENTINEL for rf in replace_froms):
        frame.replace_from = np.asarray(replace_froms, dtype="<u4").tobytes()
    if any(not math.isnan(c) for c in cum_lps):
        frame.cum_logprob = np.asarray(cum_lps, dtype="<f8").tobytes()
    if any(c != 0 for c in cached_col):
        frame.cached_tokens = np.asarray(cached_col, dtype="<u4").tobytes()
    if extras:
        frame.extra_index = np.asarray(extra_indices, dtype="<u4").tobytes()
        frame.extras.extend(extras)
    if has_any_lp:
        frame.lp_sampled = np.asarray(lp_sampled, dtype="<f4").tobytes()
        if any(r != 0 for r in lp_rank):
            frame.lp_rank = np.asarray(lp_rank, dtype="<u4").tobytes()
        if lp_topk_ids:
            frame.lp_topk_offsets = np.asarray(lp_topk_off, dtype="<u4").tobytes()
            frame.lp_topk_ids = np.asarray(lp_topk_ids, dtype="<i4").tobytes()
            frame.lp_topk_logprobs = np.asarray(lp_topk_lps, dtype="<f4").tobytes()
    return frame


def _resolve_worker_vocab_size(worker: Any) -> int:
    for attr in ("vocab_size",):
        val = getattr(worker, attr, None)
        if val:
            return int(val)
    engine = getattr(worker, "engine", None)
    if engine is not None:
        model_engine = getattr(engine, "model_engine", None)
        if model_engine is not None:
            model = getattr(model_engine, "model", None)
            cfg = getattr(model, "config", None)
            vs = getattr(cfg, "vocab_size", None)
            if vs:
                return int(vs)
    llm_args = getattr(worker, "llm_args", None)
    if llm_args is not None:
        vs = getattr(llm_args, "vocab_size", None)
        if vs:
            return int(vs)
    return 0


def build_capabilities_for_worker(
    worker: Any,
    *,
    instance_id: str = "",
    integrity_scheme: int = capabilities_pb2.INTEGRITY_SCHEME_NONE,
    key_id: str = "",
    negotiated_minor: int = PROTOCOL_MINOR,
) -> capabilities_pb2.Capabilities:
    """Synthesize an honest ``Capabilities`` snapshot from an active ``BaseWorker``."""
    caps = capabilities_pb2.Capabilities()
    llm_args = getattr(worker, "llm_args", None)
    caps.model.engine_name = "trtllm-pyexecutor"
    vocab_size = _resolve_worker_vocab_size(worker)
    if vocab_size:
        # Model config vocab_size may be padded for tensor cores; keep separate from tokenizer vocab_size.
        caps.model.vocab_size = vocab_size
    if llm_args is not None:
        caps.model.name = str(getattr(llm_args, "model", "") or "")
        caps.model.max_seq_len = int(getattr(llm_args, "max_seq_len", 0) or 0)
        caps.model.max_batch_size = int(getattr(llm_args, "max_batch_size", 0) or 0)
        caps.model.max_num_tokens = int(getattr(llm_args, "max_num_tokens", 0) or 0)
        rp = getattr(llm_args, "reasoning_parser", None)
        if rp:
            caps.model.reasoning_parser = str(rp)
        caps.beam.max_beam_width = int(getattr(llm_args, "max_beam_width", 1) or 1)
    else:
        caps.beam.max_beam_width = 1

    caps.sampling.max_num_sequences = 128
    caps.sampling.temperature.kind = capabilities_pb2.PARAM_DOMAIN_KIND_RANGE
    caps.sampling.temperature.min_value = 0.0
    caps.sampling.top_p.kind = capabilities_pb2.PARAM_DOMAIN_KIND_RANGE
    caps.sampling.top_p.min_value = 0.0
    caps.sampling.top_p.max_value = 1.0
    caps.sampling.top_k.kind = capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    caps.sampling.min_p.kind = capabilities_pb2.PARAM_DOMAIN_KIND_RANGE
    caps.sampling.min_p.min_value = 0.0
    caps.sampling.min_p.max_value = 1.0
    caps.sampling.seed.kind = capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    caps.sampling.repetition_penalty.kind = capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    caps.sampling.presence_penalty.kind = capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    caps.sampling.frequency_penalty.kind = capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    caps.sampling.top_p_decay.kind = capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    caps.sampling.top_p_min.kind = capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    caps.sampling.top_p_reset_ids.kind = capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    caps.sampling.no_repeat_ngram_size.kind = capabilities_pb2.PARAM_DOMAIN_KIND_ANY
    caps.sampling.logit_bias.supported = vocab_size > 0
    caps.logprobs.max_top_k = 20
    caps.logprobs.rank = True
    caps.logprobs.prompt.supported = True
    caps.logprobs.prompt.max_top_k = 20
    caps.proc.thinking_budget = True
    caps.guided.kinds.extend(
        [
            capabilities_pb2.GUIDED_DECODING_KIND_JSON_SCHEMA,
            capabilities_pb2.GUIDED_DECODING_KIND_JSON_OBJECT,
            capabilities_pb2.GUIDED_DECODING_KIND_REGEX,
            capabilities_pb2.GUIDED_DECODING_KIND_EBNF_GRAMMAR,
            capabilities_pb2.GUIDED_DECODING_KIND_STRUCTURAL_TAG,
            capabilities_pb2.GUIDED_DECODING_KIND_CHOICE,
        ]
    )
    # Advertise only actually implemented capabilities on the bridge.
    caps.lora.supported = True
    caps.lora.path_loading = True
    caps.lora.preload = False
    caps.sched.priority.supported = True
    caps.sched.dp_targeting = True
    caps.kv.cache_salt = True
    caps.disagg.instance_id = instance_id
    caps.disagg.phases.extend(
        [
            common_pb2.PHASE_AGGREGATED,
            common_pb2.PHASE_CONTEXT_ONLY,
            common_pb2.PHASE_GENERATION_ONLY,
        ]
    )
    caps.disagg.schedule_styles.extend(
        [
            common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
            common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
        ]
    )
    caps.disagg.supports_release = True
    caps.disagg.ctx_forces_single_token = True
    caps.disagg.digest_versions.append(1)
    caps.disagg.integrity.scheme = integrity_scheme
    if key_id:
        caps.disagg.integrity.key_ids.append(key_id)
    caps.admin.profile = hasattr(worker, "start_profile") and hasattr(worker, "stop_profile")
    caps.admin.sleep_wakeup = hasattr(worker, "sleep") and hasattr(worker, "wakeup")
    caps.admin.update_weights = False
    if negotiated_minor >= 1:
        caps.mm.image_routing_version = 0
    return caps


def proto_request_to_generation_request(
    req: request_pb2.Request,
    *,
    vocab_size: int = 0,
    client_id: Optional[int] = None,
    aux_buffers: Optional[list[bytes]] = None,
) -> GenerationRequest:
    """Translate ``request_pb2.Request`` into a validated ``GenerationRequest`` in one step."""
    if not req.HasField("stop") or not req.stop.HasField("end_id"):
        raise ValueError("stop.end_id is required on trtllm.serve_engine.v1.Request")
    if req.HasField("mm") and req.mm.mode != request_pb2.MULTIMODAL_MODE_NONE:
        raise NotImplementedError(
            "Multimodal inputs are not yet supported on Rank0ProtoBridge; "
            "rejecting instead of silently dropping media/tensors."
        )
    if req.logits_processors:
        raise NotImplementedError(
            f"Unregistered logits_processors {list(req.logits_processors)!r} on Rank0ProtoBridge"
        )

    sp_kwargs: dict[str, Any] = {}
    if req.HasField("sampling"):
        s = req.sampling
        if s.beam_width > 1:
            sp_kwargs["use_beam_search"] = True
            sp_kwargs["best_of"] = int(s.beam_width)
            sp_kwargs["n"] = (
                int(s.num_return_beams) if s.HasField("num_return_beams") else int(s.beam_width)
            )
        else:
            num_seq = int(s.num_sequences or 1)
            sp_kwargs["n"] = num_seq
            sp_kwargs["best_of"] = num_seq
        for proto_field, sp_field, cast in (
            ("temperature", "temperature", float),
            ("top_k", "top_k", int),
            ("top_p", "top_p", float),
            ("top_p_decay", "top_p_decay", float),
            ("top_p_min", "top_p_min", float),
            ("top_p_reset_ids", "top_p_reset_ids", int),
            ("min_p", "min_p", float),
            ("seed", "seed", int),
            ("repetition_penalty", "repetition_penalty", float),
            ("presence_penalty", "presence_penalty", float),
            ("frequency_penalty", "frequency_penalty", float),
            ("no_repeat_ngram_size", "no_repeat_ngram_size", int),
            ("length_penalty", "length_penalty", float),
            ("early_stopping", "early_stopping", int),
            ("beam_search_diversity_rate", "beam_search_diversity_rate", float),
        ):
            if s.HasField(proto_field):
                sp_kwargs[sp_field] = cast(getattr(s, proto_field))
        if s.logit_bias:
            if vocab_size <= 0:
                raise ValueError(
                    "Cannot materialize sampling.logit_bias when vocab_size is unknown"
                )
            import torch

            bias = torch.zeros(vocab_size, dtype=torch.float32)
            for entry in s.logit_bias:
                if not (0 <= entry.token_id < vocab_size):
                    raise ValueError(
                        f"logit_bias token_id={entry.token_id} out of range [0, {vocab_size})"
                    )
                bias[entry.token_id] = float(entry.bias)
            sp_kwargs["embedding_bias"] = bias

    st = req.stop
    # Preserve omitted max_tokens (None) so the engine derives from max_seq_len instead of 32.
    sp_kwargs["max_tokens"] = int(st.max_tokens) if st.HasField("max_tokens") else None
    if st.HasField("min_tokens"):
        sp_kwargs["min_tokens"] = int(st.min_tokens)
    sp_kwargs["end_id"] = int(st.end_id)
    sp_kwargs["pad_id"] = int(st.pad_id) if st.HasField("pad_id") else int(st.end_id)
    sp_kwargs["ignore_eos"] = bool(st.ignore_eos)
    if st.sequences:
        # Populate public stop_token_ids for single-token stops and _stop_word_ids for multi-token.
        single_stops = [int(seq.tokens[0]) for seq in st.sequences if len(seq.tokens) == 1]
        if single_stops:
            sp_kwargs["stop_token_ids"] = single_stops
    if st.bad_sequences:
        single_bads = [int(seq.tokens[0]) for seq in st.bad_sequences if len(seq.tokens) == 1]
        if single_bads:
            sp_kwargs["bad_token_ids"] = single_bads

    if req.HasField("output"):
        o = req.output
        if o.HasField("logprobs"):
            sp_kwargs["logprobs"] = int(o.logprobs)
        if o.HasField("prompt_logprobs"):
            sp_kwargs["prompt_logprobs"] = int(o.prompt_logprobs)
        sp_kwargs["return_context_logits"] = bool(o.tensors.context_logits)
        sp_kwargs["return_generation_logits"] = bool(o.tensors.generation_logits)
        sp_kwargs["return_perf_metrics"] = bool(o.metrics.perf)

    if req.HasField("guided"):
        g = req.guided
        which = g.WhichOneof("kind")
        if which == "json_schema":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(json=g.json_schema)
        elif which == "json_object":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(json_object=True)
        elif which == "regex":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(regex=g.regex)
        elif which == "ebnf_grammar":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(grammar=g.ebnf_grammar)
        elif which == "structural_tag":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(structural_tag=g.structural_tag)
        elif which == "choice":
            sp_kwargs["guided_decoding"] = GuidedDecodingParams(choice=list(g.choice.choices))

    if req.HasField("thinking_budget"):
        sp_kwargs["thinking_token_budget"] = int(req.thinking_budget.budget)

    # Allow n > 1 even when greedy if explicitly requested through the validated proto contract.
    if sp_kwargs.get("best_of", 1) > 1 and not sp_kwargs.get("use_beam_search", False):
        sp_kwargs.setdefault("temperature", 1.0)
    sp = SamplingParams(**sp_kwargs)
    # Preserve multi-token stop/bad sequences on the private encoded lists as well.
    if st.sequences:
        sp._stop_word_ids = [list(seq.tokens) for seq in st.sequences]
    if st.bad_sequences:
        sp._bad_word_ids = [list(seq.tokens) for seq in st.bad_sequences]

    lora_req = None
    if req.HasField("lora"):
        ckpt_src = "nemo" if req.lora.format == common_pb2.LORA_FORMAT_NEMO else "hf"
        lora_req = LoRARequest(
            lora_name=req.lora.name or f"lora-{req.lora.adapter_id}",
            lora_int_id=int(req.lora.adapter_id),
            lora_path=req.lora.path,
            lora_ckpt_source=ckpt_src,
        )

    sched_params = None
    if req.HasField("sched") and (
        req.sched.HasField("attention_dp_rank") or req.sched.HasField("attention_dp_relax")
    ):
        sched_params = SchedulingParams(
            attention_dp_rank=(
                int(req.sched.attention_dp_rank)
                if req.sched.HasField("attention_dp_rank")
                else None
            ),
            attention_dp_relax=(
                bool(req.sched.attention_dp_relax)
                if req.sched.HasField("attention_dp_relax")
                else True
            ),
        )

    disagg_params = None
    if req.phase != common_pb2.PHASE_AGGREGATED or req.HasField("disagg"):
        phase_to_type = {
            common_pb2.PHASE_CONTEXT_ONLY: "context_only",
            common_pb2.PHASE_GENERATION_ONLY: "generation_only",
            common_pb2.PHASE_AGGREGATED: "aggregated",
        }
        style_map = {
            common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST: DisaggScheduleStyle.CONTEXT_FIRST,
            common_pb2.SCHEDULE_STYLE_GENERATION_FIRST: DisaggScheduleStyle.GENERATION_FIRST,
        }
        handoff = disagg_pb2.KvHandoff()
        if req.HasField("disagg") and req.disagg.handoff.handoff_bytes:
            handoff.ParseFromString(req.disagg.handoff.handoff_bytes)
        disagg_params = DisaggregatedParams(
            request_type=phase_to_type.get(req.phase, "aggregated"),
            schedule_style=style_map.get(req.disagg.schedule_style),
            disagg_request_id=int(req.disagg.request_id) if req.disagg.request_id else None,
            ctx_request_id=int(handoff.ctx_engine_request_id) or None,
            first_gen_tokens=list(handoff.first_gen_tokens) or None,
            opaque_state=bytes(handoff.opaque_state) or None,
            draft_tokens=list(handoff.draft_tokens) or None,
            ctx_dp_rank=handoff.ctx_dp_rank if handoff.HasField("ctx_dp_rank") else None,
            ctx_info_endpoint=handoff.ctx_endpoint or None,
        )

    trace_headers = None
    if req.HasField("trace") and req.trace.traceparent:
        trace_headers = {"traceparent": req.trace.traceparent}
        if req.trace.tracestate:
            trace_headers["tracestate"] = req.trace.tracestate

    gen_req = GenerationRequest(
        prompt_token_ids=list(req.prompt_tokens),
        sampling_params=sp,
        lora_request=lora_req,
        streaming=bool(req.streaming),
        disaggregated_params=disagg_params,
        trace_headers=trace_headers,
        scheduling_params=sched_params,
        cache_salt=req.kv.cache_salt or None if req.HasField("kv") else None,
        encoder_input_token_ids=list(req.encoder_input_tokens) or None,
        priority=(
            float(req.sched.priority)
            if req.HasField("sched") and req.sched.HasField("priority")
            else 0.5
        ),
    )
    gen_req.set_id(int(req.handle) if client_id is None else int(client_id))
    return gen_req


class Rank0ProtoBridge:
    """Thin opt-in ZMQ-Proto bridge attached to rank-0 ``BaseWorker``."""

    def __init__(
        self,
        worker: Any,
        *,
        session_addr: str = "tcp://127.0.0.1:0",
        control_addr: str = "tcp://127.0.0.1:0",
        hmac_key: Optional[bytes] = None,
        handoff_hmac_key: Optional[bytes] = None,
        instance_id: Optional[str] = None,
        max_inflight_requests: int = _MAX_INFLIGHT_PER_SESSION,
        max_rows_per_frame: int = _MAX_ROWS_PER_FRAME,
    ) -> None:
        self._worker = worker
        self._hmac_key = bytes(hmac_key or os.urandom(32))
        env_handoff_hex = os.getenv(DISAGG_HANDOFF_KEY_ENV, "").strip()
        if handoff_hmac_key is not None:
            self._handoff_hmac_key: Optional[bytes] = bytes(handoff_hmac_key)
        elif env_handoff_hex:
            self._handoff_hmac_key = bytes.fromhex(env_handoff_hex)
        else:
            # Separate engine-only signing key by default; never reuse the frontend transport key.
            self._handoff_hmac_key = os.urandom(32)
        self._handoff_key_id = "engine-k1"
        self._instance_id = instance_id or f"bridge-{uuid.uuid4().hex[:8]}"
        self._max_inflight = max(1, int(max_inflight_requests))
        self._max_rows_per_frame = max(1, int(max_rows_per_frame))
        self._info_file_path: Optional[str] = None

        self._ctx = zmq.Context()
        self._session_sock = self._ctx.socket(zmq.ROUTER)
        self._session_sock.set_hwm(_DEFAULT_SESSION_HWM)
        self._session_sock.bind(session_addr)
        self.session_addr: str = self._session_sock.getsockopt(zmq.LAST_ENDPOINT).decode()

        self._control_sock = self._ctx.socket(zmq.ROUTER)
        self._control_sock.set_hwm(_DEFAULT_CONTROL_HWM)
        self._control_sock.bind(control_addr)
        self.control_addr: str = self._control_sock.getsockopt(zmq.LAST_ENDPOINT).decode()

        integrity_scheme = (
            capabilities_pb2.INTEGRITY_SCHEME_HMAC_SHA256
            if self._handoff_hmac_key
            else capabilities_pb2.INTEGRITY_SCHEME_NONE
        )
        self._caps = build_capabilities_for_worker(
            worker,
            instance_id=self._instance_id,
            integrity_scheme=integrity_scheme,
            key_id=self._handoff_key_id if self._handoff_hmac_key else "",
        )
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._dead_broadcasted = False

        self._next_session_id = 1
        self._sessions: dict[bytes, int] = {}
        self._session_minor: dict[bytes, int] = {}
        self._frame_seqs: dict[bytes, int] = {}
        self._consumed_seqs: dict[bytes, int] = {}
        self._batch_seqs: dict[bytes, int] = {}
        # Session-fenced ownership: internal_id -> (identity, session_id, handle, meta)
        self._active_reqs: dict[int, tuple[bytes, int, int, dict[str, Any]]] = {}
        self._handle_to_internal: dict[tuple[bytes, int, int], int] = {}
        self._next_internal_id = _BRIDGE_CLIENT_ID_OFFSET + 1
        self._incoming_responses: queue.Queue[Any] = queue.Queue()
        self._active_handoffs: dict[int, tuple[disagg_pb2.KvHandoff, Optional[int]]] = {}
        self._iter_counter = 0

    @property
    def hmac_key(self) -> bytes:
        return self._hmac_key

    @property
    def instance_id(self) -> str:
        return self._instance_id

    @property
    def handoff_hmac_key(self) -> Optional[bytes]:
        return self._handoff_hmac_key

    def endpoint_spec(self) -> dict[str, str]:
        return {
            "session_addr": self.session_addr,
            "control_addr": self.control_addr,
            "hmac_key_hex": self._hmac_key.hex(),
            "instance_id": self._instance_id,
        }

    def write_info_file(self, path: str) -> None:
        """Atomically write endpoint discovery info with exclusive 0600 permissions."""
        self._info_file_path = path
        tmp_path = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        fd = os.open(tmp_path, flags, 0o600)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.endpoint_spec(), fh)
            self._info_file_ino = os.stat(tmp_path).st_ino
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def sign_handoff(self, handoff: disagg_pb2.KvHandoff) -> disagg_pb2.SignedHandoff:
        raw = handoff.SerializeToString()
        if not self._handoff_hmac_key:
            return disagg_pb2.SignedHandoff(handoff_bytes=raw)
        mac = _compute_handoff_mac(self._handoff_hmac_key, self._handoff_key_id, raw)
        return disagg_pb2.SignedHandoff(handoff_bytes=raw, mac=mac, key_id=self._handoff_key_id)

    def verify_handoff(
        self,
        signed: disagg_pb2.SignedHandoff,
        *,
        expected_disagg_id: Optional[int] = None,
        expected_digest: Optional[bytes] = None,
    ) -> disagg_pb2.KvHandoff:
        if self._handoff_hmac_key:
            if not signed.mac:
                raise ValueError("Missing required SignedHandoff MAC")
            expected = _compute_handoff_mac(
                self._handoff_hmac_key, signed.key_id, signed.handoff_bytes
            )
            if not hmac.compare_digest(signed.mac, expected):
                raise ValueError("SignedHandoff HMAC verification failed")
        handoff = disagg_pb2.KvHandoff()
        handoff.ParseFromString(signed.handoff_bytes)
        if expected_disagg_id and int(handoff.disagg_request_id) != int(expected_disagg_id):
            raise ValueError(
                f"SignedHandoff disagg_request_id={handoff.disagg_request_id} != "
                f"request.disagg.request_id={expected_disagg_id}"
            )
        if expected_digest and handoff.request_digest and handoff.request_digest != expected_digest:
            raise ValueError("SignedHandoff request_digest mismatch")
        return handoff

    def intercept_responses(self, responses: list[Any]) -> list[Any]:
        """Claim responses belonging to ProtoBridge requests before IPC pickling."""
        remaining: list[Any] = []
        for rsp in responses:
            cid = int(getattr(rsp, "client_id", 0))
            if cid in self._active_reqs:
                self._incoming_responses.put(rsp)
            else:
                remaining.append(rsp)
        return remaining

    def start(self) -> None:
        self._worker._proto_bridge = self
        self._thread = threading.Thread(
            target=self._serve_loop, name="rank0_proto_bridge", daemon=True
        )
        self._thread.start()
        logger.info(
            "Rank0ProtoBridge listening on session=%s control=%s",
            self.session_addr,
            self.control_addr,
        )

    def stop(self) -> None:
        if getattr(self._worker, "_proto_bridge", None) is self:
            self._worker._proto_bridge = None
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self._info_file_path:
            try:
                expected_ino = getattr(self, "_info_file_ino", None)
                if expected_ino is None or os.stat(self._info_file_path).st_ino == expected_ino:
                    os.unlink(self._info_file_path)
            except OSError:
                pass
            self._info_file_path = None
        self._session_sock.close(linger=500)
        self._control_sock.close(linger=500)
        self._ctx.term()

    def _is_worker_dead(self) -> bool:
        fn = getattr(self._worker, "_has_background_error", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                return False
        return False

    def _serve_loop(self) -> None:
        poller = zmq.Poller()
        poller.register(self._session_sock, zmq.POLLIN)
        poller.register(self._control_sock, zmq.POLLIN)
        while not self._stop_event.is_set():
            try:
                events = dict(poller.poll(timeout=10))
                if self._session_sock in events:
                    frames = self._session_sock.recv_multipart()
                    if len(frames) >= 2:
                        self._handle_session_frames(frames[0], frames[1:])
                if self._control_sock in events:
                    frames = self._control_sock.recv_multipart()
                    if len(frames) >= 2:
                        self._handle_control_frames(frames[0], frames[1:])
                self._drain_worker_responses()
                if not self._dead_broadcasted and self._is_worker_dead():
                    self._broadcast_engine_dead("Underlying executor reported a fatal error")
            except Exception:
                logger.exception("Rank0ProtoBridge isolated loop error; continuing")

    def _broadcast_engine_dead(self, message: str) -> None:
        self._dead_broadcasted = True
        notice = session_pb2.SessionNotice(
            kind=session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD,
            message=message,
        )
        for ident in list(self._sessions):
            try:
                self._send_server_msg(ident, session_pb2.ServerMessage(notice=notice))
            except Exception:
                pass

    def _retire_identity_requests(self, identity: bytes) -> None:
        """Retire any active requests owned by an earlier session on the same ZMQ identity."""
        stale_ids = [
            iid for iid, (owner, _, _, _) in self._active_reqs.items() if owner == identity
        ]
        for iid in stale_ids:
            owner, sid, handle, _ = self._active_reqs.pop(iid)
            self._handle_to_internal.pop((owner, sid, handle), None)
            if hasattr(self._worker, "abort_request"):
                try:
                    self._worker.abort_request(iid)
                except Exception:
                    pass
            if hasattr(self._worker, "_pop_result"):
                try:
                    self._worker._pop_result(iid)
                except Exception:
                    pass

    def _handle_session_frames(self, identity: bytes, frames: list[bytes]) -> None:
        try:
            proto_bytes, aux_buffers = unpack_session_frames(self._hmac_key, frames)
        except WireFramingError as exc:
            logger.warning("Rank0ProtoBridge dropped invalid session frame: %s", exc)
            return
        msg = session_pb2.ClientMessage()
        try:
            msg.ParseFromString(proto_bytes)
        except DecodeError as exc:
            logger.warning("Rank0ProtoBridge dropped malformed ClientMessage: %s", exc)
            return

        payload = msg.WhichOneof("payload")
        if payload == "open":
            req_ver = msg.open.version
            if req_ver.major != PROTOCOL_MAJOR:
                notice = session_pb2.SessionNotice(
                    kind=session_pb2.SESSION_NOTICE_KIND_ENGINE_DEAD,
                    message=f"Unsupported protocol major version {req_ver.major}",
                )
                self._send_server_msg(identity, session_pb2.ServerMessage(notice=notice))
                return
            # Fence reconnects on the same identity by retiring old session requests.
            self._retire_identity_requests(identity)
            sid = self._next_session_id
            self._next_session_id += 1
            neg_minor = min(PROTOCOL_MINOR, int(req_ver.minor))
            self._sessions[identity] = sid
            self._session_minor[identity] = neg_minor
            self._frame_seqs[identity] = 0
            self._consumed_seqs[identity] = 0
            self._batch_seqs[identity] = 0
            caps = build_capabilities_for_worker(
                self._worker,
                instance_id=self._instance_id,
                integrity_scheme=self._caps.disagg.integrity.scheme,
                key_id=self._handoff_key_id if self._handoff_hmac_key else "",
                negotiated_minor=neg_minor,
            )
            accepted = session_pb2.SessionAccepted(
                version=common_pb2.ProtocolVersion(major=PROTOCOL_MAJOR, minor=neg_minor),
                session_id=sid,
                capabilities=caps,
                limits=session_pb2.SessionLimits(
                    max_rows_per_frame=self._max_rows_per_frame,
                    max_frame_bytes=16 * 1024 * 1024,
                    max_inflight_requests=self._max_inflight,
                    max_submit_batch=64,
                    max_submit_bytes=16 * 1024 * 1024,
                    max_request_bytes=8 * 1024 * 1024,
                    max_inline_tensor_bytes=65536,
                    progress_interval_frames=8,
                    progress_interval_ms=250,
                ),
                host_clock_ns=time.monotonic_ns(),
            )
            self._send_server_msg(identity, session_pb2.ServerMessage(accepted=accepted))
            return

        if identity not in self._sessions:
            logger.warning("Rank0ProtoBridge ignored %s before SessionOpen", payload)
            return

        sid = self._sessions[identity]
        if payload == "submit_batch":
            if msg.submit_batch.consumed_frame_seq:
                self._consumed_seqs[identity] = max(
                    self._consumed_seqs.get(identity, 0),
                    int(msg.submit_batch.consumed_frame_seq),
                )
            self._handle_submit_batch(identity, sid, msg.submit_batch, aux_buffers)
        elif payload == "cancel_batch":
            if msg.cancel_batch.consumed_frame_seq:
                self._consumed_seqs[identity] = max(
                    self._consumed_seqs.get(identity, 0),
                    int(msg.cancel_batch.consumed_frame_seq),
                )
            if msg.cancel_batch.all:
                # Abort in-flight requests without dropping ownership so terminal CANCELLED rows still deliver.
                for iid, (owner, req_sid, _, _) in list(self._active_reqs.items()):
                    if (
                        owner == identity
                        and req_sid == sid
                        and hasattr(self._worker, "abort_request")
                    ):
                        self._worker.abort_request(iid)
            else:
                for item in msg.cancel_batch.cancels:
                    internal_id = self._handle_to_internal.get((identity, sid, int(item.handle)))
                    if internal_id is not None and hasattr(self._worker, "abort_request"):
                        self._worker.abort_request(internal_id)
        elif payload == "progress":
            self._consumed_seqs[identity] = max(
                self._consumed_seqs.get(identity, 0),
                int(msg.progress.consumed_frame_seq),
            )

    def _session_inflight_count(self, identity: bytes, sid: int) -> int:
        return sum(
            1 for owner, s, _, _ in self._active_reqs.values() if owner == identity and s == sid
        )

    def _handle_submit_batch(
        self,
        identity: bytes,
        sid: int,
        batch: session_pb2.SubmitBatch,
        aux_buffers: list[bytes],
    ) -> None:
        self._batch_seqs[identity] = self._batch_seqs.get(identity, 0) + 1
        ack = common_pb2.SubmitAck(batch_seq=self._batch_seqs[identity])
        vocab_size = int(self._caps.model.vocab_size or 0)
        use_real_worker = hasattr(self._worker, "submit") and hasattr(
            self._worker, "_await_response_helper"
        )
        seen_in_batch: set[int] = set()

        for idx, req in enumerate(batch.requests):
            handle = int(req.handle)
            if handle in seen_in_batch or (identity, sid, handle) in self._handle_to_internal:
                ack.rejected.add(
                    index=idx,
                    handle=handle,
                    error=common_pb2.ErrorInfo(
                        code=common_pb2.ERROR_CODE_DUPLICATE_HANDLE,
                        message=f"Duplicate active request handle {handle}",
                    ),
                )
                continue
            seen_in_batch.add(handle)

            if self._session_inflight_count(identity, sid) >= self._max_inflight:
                ack.rejected.add(
                    index=idx,
                    handle=handle,
                    error=common_pb2.ErrorInfo(
                        code=common_pb2.ERROR_CODE_OVERLOADED,
                        message=f"Session max_inflight_requests={self._max_inflight} exceeded",
                    ),
                )
                continue

            internal_id: Optional[int] = None
            registered = False
            try:
                req_max_tokens = (
                    int(req.stop.max_tokens)
                    if req.HasField("stop") and req.stop.HasField("max_tokens")
                    else None
                )
                req_digest = _compute_request_digest(list(req.prompt_tokens), req_max_tokens)
                if req.phase == common_pb2.PHASE_GENERATION_ONLY:
                    self.verify_handoff(
                        req.disagg.handoff,
                        expected_disagg_id=int(req.disagg.request_id) or None,
                        expected_digest=req_digest,
                    )
                internal_id = self._next_internal_id if use_real_worker else handle
                if use_real_worker:
                    self._next_internal_id += 1
                gen_req = proto_request_to_generation_request(
                    req,
                    vocab_size=vocab_size,
                    client_id=internal_id,
                    aux_buffers=aux_buffers,
                )
                meta = {
                    "prompt_len": len(req.prompt_tokens),
                    "max_tokens": req_max_tokens or 0,
                    "use_beam": bool(req.HasField("sampling") and req.sampling.beam_width > 1),
                    "seen_first": False,
                    "phase": int(req.phase),
                    "schedule_style": int(req.disagg.schedule_style)
                    if req.HasField("disagg")
                    else 0,
                    "disagg_request_id": int(req.disagg.request_id)
                    if req.HasField("disagg")
                    else 0,
                    "request_digest": req_digest,
                }
                self._active_reqs[internal_id] = (identity, sid, handle, meta)
                self._handle_to_internal[(identity, sid, handle)] = internal_id
                registered = True
                if use_real_worker:
                    self._worker.submit(gen_req)
                else:
                    self._worker._enqueue_request(gen_req)
            except NotImplementedError as exc:
                if registered and internal_id is not None:
                    self._active_reqs.pop(internal_id, None)
                    self._handle_to_internal.pop((identity, sid, handle), None)
                ack.rejected.add(
                    index=idx,
                    handle=handle,
                    error=common_pb2.ErrorInfo(
                        code=common_pb2.ERROR_CODE_UNSUPPORTED,
                        message=str(exc),
                    ),
                )
            except ValueError as exc:
                if registered and internal_id is not None:
                    self._active_reqs.pop(internal_id, None)
                    self._handle_to_internal.pop((identity, sid, handle), None)
                code = (
                    common_pb2.ERROR_CODE_HANDOFF_INVALID
                    if "SignedHandoff" in str(exc)
                    else common_pb2.ERROR_CODE_INVALID_ARGUMENT
                )
                ack.rejected.add(
                    index=idx,
                    handle=handle,
                    error=common_pb2.ErrorInfo(code=code, message=str(exc)),
                )
            except Exception as exc:
                if registered and internal_id is not None:
                    self._active_reqs.pop(internal_id, None)
                    self._handle_to_internal.pop((identity, sid, handle), None)
                ack.rejected.add(
                    index=idx,
                    handle=handle,
                    error=common_pb2.ErrorInfo(
                        code=common_pb2.ERROR_CODE_INTERNAL,
                        message=str(exc),
                    ),
                )
        self._send_server_msg(identity, session_pb2.ServerMessage(submit_ack=ack))

    def _drain_worker_responses(self) -> None:
        responses: list[Any] = []
        while True:
            try:
                responses.append(self._incoming_responses.get_nowait())
            except queue.Empty:
                break
        if (
            not responses
            and not hasattr(self._worker, "_await_response_helper")
            and hasattr(self._worker, "await_responses")
        ):
            try:
                responses = self._worker.await_responses(timeout=0.0) or []
            except Exception:
                return
        if not responses:
            return
        self._iter_counter += 1
        by_identity: dict[bytes, list[dict[str, Any]]] = {}
        for rsp in responses:
            internal_id = int(getattr(rsp, "client_id", 0))
            entry = self._active_reqs.get(internal_id)
            if entry is None:
                continue
            identity, sid, handle, meta = entry
            if self._sessions.get(identity) != sid:
                self._active_reqs.pop(internal_id, None)
                continue
            try:
                rows = self._response_to_rows(handle, internal_id, rsp, meta)
            except Exception as exc:
                rows = [
                    {
                        "handle": handle,
                        "tokens": [],
                        "finish": common_pb2.FINISH_REASON_ERROR,
                        "row_flags": (
                            common_pb2.ROW_FLAG_SEQ_FINAL | common_pb2.ROW_FLAG_REQUEST_DONE
                        ),
                        "extra": output_pb2.RowExtra(
                            error=common_pb2.ErrorInfo(
                                code=common_pb2.ERROR_CODE_INTERNAL,
                                message=f"Bridge response conversion error: {exc}",
                            )
                        ),
                    }
                ]
            by_identity.setdefault(identity, []).extend(rows)
            if any(r["row_flags"] & common_pb2.ROW_FLAG_REQUEST_DONE for r in rows):
                self._active_reqs.pop(internal_id, None)
                self._handle_to_internal.pop((identity, sid, handle), None)
                if hasattr(self._worker, "_pop_result"):
                    self._worker._pop_result(internal_id)

        for identity, rows in by_identity.items():
            # Split output rows to honor advertised max_rows_per_frame.
            for idx in range(0, len(rows), self._max_rows_per_frame):
                chunk = rows[idx : idx + self._max_rows_per_frame]
                self._frame_seqs[identity] = self._frame_seqs.get(identity, 0) + 1
                frame = _pack_columnar_frame(
                    frame_seq=self._frame_seqs[identity],
                    iter_num=self._iter_counter,
                    rows=chunk,
                    acks=[],
                )
                self._send_server_msg(identity, session_pb2.ServerMessage(frame=frame))

    def _response_to_rows(
        self,
        handle: int,
        internal_id: int,
        rsp: Any,
        meta: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if rsp.has_error():
            extra = output_pb2.RowExtra(
                error=common_pb2.ErrorInfo(
                    code=common_pb2.ERROR_CODE_INTERNAL,
                    message=str(rsp.error_msg),
                )
            )
            return [
                {
                    "handle": handle,
                    "tokens": [],
                    "finish": common_pb2.FINISH_REASON_ERROR,
                    "row_flags": common_pb2.ROW_FLAG_SEQ_FINAL | common_pb2.ROW_FLAG_REQUEST_DONE,
                    "extra": extra,
                }
            ]
        res = rsp.result
        if (
            hasattr(res, "_result")
            and isinstance(res._result, bytes)
            and hasattr(res, "deserialize")
        ):
            res.deserialize()
        raw_ids = getattr(res, "output_token_ids", None)
        if not raw_ids and hasattr(res, "get_result"):
            inner = res.get_result()
            raw_ids = getattr(inner, "output_token_ids", None)
        if raw_ids and isinstance(raw_ids[0], (list, tuple)):
            seq_vectors = [[int(t) for t in vec] for vec in raw_ids]
        elif raw_ids:
            seq_vectors = [[int(t) for t in raw_ids]]
        else:
            seq_vectors = [[]]

        is_final = bool(getattr(res, "is_final", False))
        seq_index_base = int(getattr(res, "sequence_index", 0) or 0)
        finish_reasons = getattr(res, "finish_reasons", None) or []
        cum_log_probs = getattr(res, "cum_log_probs", None) or []
        log_probs = getattr(res, "log_probs", None) or []
        cached_toks = int(getattr(res, "cached_tokens", 0) or 0)
        ctx_params = getattr(res, "context_phase_params", None)
        use_beam = bool(meta.get("use_beam", False))

        rows: list[dict[str, Any]] = []
        for idx, toks in enumerate(seq_vectors):
            seq_idx = idx if len(seq_vectors) > 1 else seq_index_base
            flags = 0
            extra = output_pb2.RowExtra()
            has_extra = False
            if not meta.get("seen_first") and idx == 0:
                meta["seen_first"] = True
                flags |= common_pb2.ROW_FLAG_FIRST_ROW
                extra.prompt_info.CopyFrom(
                    output_pb2.PromptInfo(
                        engine_request_id=internal_id,
                        prompt_len=int(meta.get("prompt_len", 0)),
                        max_tokens=int(meta.get("max_tokens", 0)),
                    )
                )
                has_extra = True

            native_fr = finish_reasons[idx] if idx < len(finish_reasons) else None
            finish = _map_native_finish_reason(native_fr, is_final=is_final)

            if is_final:
                flags |= common_pb2.ROW_FLAG_SEQ_FINAL
                if idx == len(seq_vectors) - 1:
                    flags |= common_pb2.ROW_FLAG_REQUEST_DONE
                extra.final_info.CopyFrom(
                    output_pb2.FinalInfo(
                        usage=output_pb2.Usage(
                            prompt_tokens=int(meta.get("prompt_len", 0)),
                            completion_tokens=len(toks),
                            cached_tokens=cached_toks,
                        )
                    )
                )
                has_extra = True

            if ctx_params is not None and idx == 0:
                finish = common_pb2.FINISH_REASON_CONTEXT_DONE
                disagg_id = int(
                    meta.get("disagg_request_id") or getattr(ctx_params, "req_id", handle)
                )
                handoff = disagg_pb2.KvHandoff(
                    disagg_request_id=disagg_id,
                    ctx_instance_id=self._instance_id,
                    ctx_engine_request_id=int(getattr(ctx_params, "req_id", internal_id)),
                    ctx_endpoint=str(getattr(ctx_params, "disagg_info_endpoint", "") or ""),
                    first_gen_tokens=[
                        int(t) for t in (getattr(ctx_params, "first_gen_tokens", ()) or ())
                    ],
                    draft_tokens=[int(t) for t in (getattr(ctx_params, "draft_tokens", ()) or ())],
                    opaque_state=bytes(getattr(ctx_params, "opaque_state", b"") or b""),
                    schedule_style=int(
                        meta.get("schedule_style") or common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST
                    ),
                    request_digest=bytes(meta.get("request_digest", b"")),
                    digest_version=1,
                )
                if getattr(ctx_params, "ctx_dp_rank", None) is not None:
                    handoff.ctx_dp_rank = int(ctx_params.ctx_dp_rank)
                self._active_handoffs[disagg_id] = (handoff, internal_id)
                extra.handoff.CopyFrom(self.sign_handoff(handoff))
                has_extra = True

            rows.append(
                {
                    "handle": handle,
                    "seq": seq_idx,
                    "tokens": toks,
                    "finish": finish,
                    "row_flags": flags,
                    "replace_from": 0 if use_beam else _NO_REPLACE_SENTINEL,
                    "cum_logprob": float(cum_log_probs[idx]) if idx < len(cum_log_probs) else None,
                    "cached_tokens": cached_toks,
                    "logprobs": log_probs[idx] if idx < len(log_probs) else None,
                    "extra": extra if has_extra else None,
                }
            )
        return rows

    def _handle_control_frames(self, identity: bytes, frames: list[bytes]) -> None:
        try:
            method, call_id, _, body = unpack_control_frames(self._hmac_key, frames)
        except WireFramingError as exc:
            logger.warning("Rank0ProtoBridge dropped invalid control frame: %s", exc)
            return
        req_cls = CONTROL_REQUEST_TYPES[method]
        req = req_cls()
        try:
            req.ParseFromString(body)
        except DecodeError as exc:
            err = common_pb2.ErrorInfo(
                code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                message=f"Malformed {req_cls.__name__}: {exc}",
            )
            reply = pack_control_frames(
                self._hmac_key, method, call_id, err.SerializeToString(), is_error=True
            )
            self._control_sock.send_multipart([identity, *reply])
            return
        try:
            resp = self._dispatch_control(method, req)
            reply = pack_control_frames(
                self._hmac_key, method, call_id, resp.SerializeToString(), is_error=False
            )
        except NotImplementedError as exc:
            err = common_pb2.ErrorInfo(code=common_pb2.ERROR_CODE_UNSUPPORTED, message=str(exc))
            reply = pack_control_frames(
                self._hmac_key, method, call_id, err.SerializeToString(), is_error=True
            )
        except ValueError as exc:
            err = common_pb2.ErrorInfo(
                code=common_pb2.ERROR_CODE_INVALID_ARGUMENT, message=str(exc)
            )
            reply = pack_control_frames(
                self._hmac_key, method, call_id, err.SerializeToString(), is_error=True
            )
        except Exception as exc:
            err = common_pb2.ErrorInfo(code=common_pb2.ERROR_CODE_INTERNAL, message=str(exc))
            reply = pack_control_frames(
                self._hmac_key, method, call_id, err.SerializeToString(), is_error=True
            )
        self._control_sock.send_multipart([identity, *reply])

    def _dispatch_control(self, method: ControlMethod, req: Any) -> Any:
        if method == ControlMethod.GET_INFO:
            return control_pb2.GetInfoResponse(
                capabilities=self._caps,
                server=control_pb2.ServerRuntimeInfo(
                    version=common_pb2.ProtocolVersion(major=PROTOCOL_MAJOR, minor=PROTOCOL_MINOR),
                    host_build="rank0-proto-bridge",
                    host_clock_ns=time.monotonic_ns(),
                ),
            )
        if method == ControlMethod.HEALTH:
            state = (
                control_pb2.HEALTH_STATE_DEAD
                if self._is_worker_dead()
                else control_pb2.HEALTH_STATE_SERVING
            )
            return control_pb2.HealthResponse(
                state=state,
                active_handoffs=len(self._active_handoffs),
            )
        if method == ControlMethod.GET_LOAD:
            return control_pb2.LoadInfo(
                inflight_handles=len(self._active_reqs),
                sampled_at_unix_nanos=time.time_ns(),
            )
        if method == ControlMethod.GET_KV_CAPACITY:
            cap = (
                self._worker.fetch_kv_cache_capacity()
                if hasattr(self._worker, "fetch_kv_cache_capacity")
                else {}
            ) or {}
            # Support both PyExecutor camelCase keys and snake_case fallback.
            max_blocks = int(cap.get("maxNumBlocks", cap.get("max_blocks", 0)) or 0)
            toks_per_blk = int(cap.get("tokensPerBlock", cap.get("tokens_per_block", 0)) or 0)
            max_tokens = int(
                cap.get("maxNumTokens", cap.get("max_tokens", max_blocks * toks_per_blk)) or 0
            )
            return control_pb2.KvCapacityResponse(
                max_blocks=max_blocks,
                tokens_per_block=toks_per_blk,
                max_tokens=max_tokens,
            )
        if method == ControlMethod.RELEASE_HANDOFFS:
            resp = control_pb2.ReleaseHandoffsResponse()
            for key in req.items:
                if key.ctx_instance_id and key.ctx_instance_id != self._instance_id:
                    raise ValueError(
                        f"HandoffKey.ctx_instance_id={key.ctx_instance_id!r} != "
                        f"bridge instance_id={self._instance_id!r}"
                    )
                entry = self._active_handoffs.pop(int(key.disagg_request_id), None)
                if entry is not None:
                    _, internal_id = entry
                    if internal_id is not None and hasattr(self._worker, "abort_request"):
                        try:
                            self._worker.abort_request(internal_id)
                        except Exception:
                            pass
                    status = control_pb2.RELEASE_HANDOFF_STATUS_RELEASED
                else:
                    status = control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND
                resp.results.add(key=key, status=status)
            return resp
        if method == ControlMethod.GET_TRANSCEIVER_STATE:
            state = b""
            if hasattr(self._worker, "get_data_transceiver_state"):
                raw = self._worker.get_data_transceiver_state()
                if raw:
                    state = bytes(raw)
            return control_pb2.GetTransceiverStateResponse(state=state)
        if method == ControlMethod.ADMIN:
            which = req.WhichOneof("command")
            if which == "start_profile" and hasattr(self._worker, "start_profile"):
                cmd = req.start_profile
                self._worker.start_profile(
                    output_dir=cmd.output_dir or None,
                    num_steps=cmd.num_steps or None,
                    start_step=cmd.start_step,
                    activities=list(cmd.activities) or None,
                )
                return control_pb2.AdminResponse(message="ok")
            if which == "stop_profile" and hasattr(self._worker, "stop_profile"):
                self._worker.stop_profile()
                return control_pb2.AdminResponse(message="ok")
            if which == "sleep" and hasattr(self._worker, "sleep"):
                self._worker.sleep(list(req.sleep.tags) or None)
                return control_pb2.AdminResponse(message="ok")
            if which == "wakeup" and hasattr(self._worker, "wakeup"):
                self._worker.wakeup(list(req.wakeup.tags) or None)
                return control_pb2.AdminResponse(message="ok")
            raise NotImplementedError(
                f"Admin command {which!r} is not supported by Rank0ProtoBridge"
            )
        raise NotImplementedError(
            f"Control method {method.name} is not supported by Rank0ProtoBridge"
        )

    def _send_server_msg(self, identity: bytes, msg: session_pb2.ServerMessage) -> None:
        frames = pack_session_frames(self._hmac_key, msg.SerializeToString())
        self._session_sock.send_multipart([identity, *frames])


__all__ = [
    "DISAGG_HANDOFF_KEY_ENV",
    "PROTO_ZMQ_ENV",
    "PROTO_ZMQ_VALUE",
    "Rank0ProtoBridge",
    "build_capabilities_for_worker",
    "is_proto_zmq_enabled",
    "proto_request_to_generation_request",
]
