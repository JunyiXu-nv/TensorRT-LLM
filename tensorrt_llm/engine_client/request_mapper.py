# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frontend request mapper converting serving/LLM inputs into ``trtllm.serve_engine.v1.Request``."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np

from tensorrt_llm.contracts.serve_engine.v1 import common_pb2, disagg_pb2, request_pb2

from .frame_decoder import encode_tensor_ref
from .handoff import decode_signed_handoff_b64
from .interface import EngineCapabilityError

_PHASE_MAP: dict[str, int] = {
    "aggregated": common_pb2.PHASE_AGGREGATED,
    "context_and_generation": common_pb2.PHASE_AGGREGATED,
    "context_only": common_pb2.PHASE_CONTEXT_ONLY,
    "generation_only": common_pb2.PHASE_GENERATION_ONLY,
}

_SCHEDULE_STYLE_STR_MAP: dict[str, int] = {
    "context_first": common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
    "generation_first": common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
}


def _resolve_schedule_style(style: Any) -> int:
    """Map native ``DisaggScheduleStyle`` IntEnum, proto enum, or string to ``common_pb2.ScheduleStyle``."""
    if style is None:
        return common_pb2.SCHEDULE_STYLE_UNSPECIFIED
    # Handle IntEnum (DisaggScheduleStyle.CONTEXT_FIRST == 0, GENERATION_FIRST == 1) by name first.
    name = getattr(style, "name", None)
    if isinstance(name, str):
        key = name.lower()
        if key in _SCHEDULE_STYLE_STR_MAP:
            return _SCHEDULE_STYLE_STR_MAP[key]
    if isinstance(style, str):
        return _SCHEDULE_STYLE_STR_MAP.get(
            style.strip().lower(), common_pb2.SCHEDULE_STYLE_UNSPECIFIED
        )
    if isinstance(style, int):
        # Proto ScheduleStyle values are 1 (CONTEXT_FIRST) / 2 (GENERATION_FIRST);
        # native DisaggScheduleStyle values are 0 / 1 (handled via .name above).
        if style in (
            common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
            common_pb2.SCHEDULE_STYLE_GENERATION_FIRST,
        ):
            return style
    return common_pb2.SCHEDULE_STYLE_UNSPECIFIED


def _to_token_list(tokens: Any) -> list[int]:
    if tokens is None:
        return []
    if isinstance(tokens, np.ndarray):
        return [int(t) for t in tokens.tolist()]
    return [int(t) for t in tokens]


def _normalize_token_sequences(
    token_ids: Any,
    text_words: Any,
    tokenizer: Any,
) -> list[list[int]]:
    """Assemble stop/bad token sequences: explicit token_ids first, then tokenized strings."""
    result: list[list[int]] = []
    if token_ids is not None:
        if isinstance(token_ids, int):
            result.append([int(token_ids)])
        else:
            for item in token_ids:
                if isinstance(item, int):
                    result.append([int(item)])
                elif isinstance(item, Sequence):
                    seq = [int(t) for t in item]
                    if seq:
                        result.append(seq)
    if text_words is not None and tokenizer is not None:
        words = [text_words] if isinstance(text_words, str) else list(text_words)
        for word in words:
            if not word:
                continue
            try:
                encoded = tokenizer.encode(word, add_special_tokens=False)
            except TypeError:
                encoded = tokenizer.encode(word)
            seq = [int(t) for t in encoded]
            if seq and seq not in result:
                result.append(seq)
    return result


def _extract_sparse_logit_bias(raw: Any) -> list[tuple[int, float]]:
    """Extract sparse ``(token_id, bias)`` pairs without mistaking sparse tuples for dense arrays."""
    if raw is None:
        return []
    pairs: list[tuple[int, float]] = []
    if isinstance(raw, Mapping):
        for tok, val in raw.items():
            fval = float(val)
            if fval != 0.0:
                pairs.append((int(tok), fval))
    elif hasattr(raw, "detach") and hasattr(raw, "cpu"):
        arr = raw.detach().cpu().numpy().ravel()
        nz = np.nonzero(arr)[0]
        pairs = [(int(idx), float(arr[idx])) for idx in nz]
    elif isinstance(raw, np.ndarray):
        arr = raw.ravel()
        nz = np.nonzero(arr)[0]
        pairs = [(int(idx), float(arr[idx])) for idx in nz]
    elif isinstance(raw, (list, tuple)):
        if raw and isinstance(raw[0], (tuple, list)) and len(raw[0]) == 2:
            # OpenAI / SamplingParams sparse tuple format: ((token_id, bias), ...)
            for item in raw:
                if not isinstance(item, (tuple, list)) or len(item) != 2:
                    raise EngineCapabilityError(
                        f"Malformed sparse logit_bias entry: {item!r}",
                        field="sampling.logit_bias",
                        code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                    )
                tok_id, val = int(item[0]), float(item[1])
                if val != 0.0:
                    pairs.append((tok_id, val))
        else:
            # Dense 1D Python list of float biases indexed by token_id.
            for idx, val in enumerate(raw):
                fval = float(val)
                if fval != 0.0:
                    pairs.append((idx, fval))
    else:
        raise EngineCapabilityError(
            f"Unsupported logit_bias type: {type(raw).__name__}",
            field="sampling.logit_bias",
            code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        )

    seen: set[int] = set()
    for tok_id, _ in pairs:
        if tok_id in seen:
            raise EngineCapabilityError(
                f"Duplicate token_id {tok_id} in sampling.logit_bias",
                field="sampling.logit_bias",
                code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            )
        seen.add(tok_id)
    return pairs


class RequestMapper:
    """Translates high-level serving / LLM arguments into a ``request_pb2.Request``."""

    def __init__(
        self,
        *,
        tokenizer: Any = None,
        default_end_id: Optional[int] = None,
        default_pad_id: Optional[int] = None,
        max_inline_tensor_bytes: int = 65536,
    ) -> None:
        self._tokenizer = tokenizer
        self._default_end_id = default_end_id
        self._default_pad_id = default_pad_id
        self._max_inline_tensor_bytes = max_inline_tensor_bytes

    def build_request(
        self,
        *,
        handle: int,
        request_id: str,
        prompt_token_ids: Any,
        sampling_params: Any = None,
        streaming: bool = False,
        lora_request: Any = None,
        prompt_adapter_request: Any = None,
        kv_cache_retention_config: Any = None,
        disaggregated_params: Any = None,
        trace_headers: Optional[Mapping[str, str]] = None,
        multimodal_params: Any = None,
        scheduling_params: Any = None,
        conversation_params: Any = None,
        cache_salt: Optional[str] = None,
        encoder_input_token_ids: Any = None,
        priority: Optional[float] = None,
        kv_hints: Any = None,
    ) -> tuple[request_pb2.Request, list[bytes]]:
        """Build a proto ``Request`` plus any out-of-band ZMQ auxiliary tensor buffers."""
        if prompt_adapter_request is not None:
            raise EngineCapabilityError(
                "prompt_adapter_request is not supported by trtllm.serve_engine.v1",
                field="prompt_adapter_request",
                code=common_pb2.ERROR_CODE_UNSUPPORTED,
            )

        prompt_tokens = _to_token_list(prompt_token_ids)
        if not prompt_tokens:
            raise EngineCapabilityError(
                "prompt_tokens must be non-empty",
                field="prompt_tokens",
                code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            )

        aux_buffers: list[bytes] = []
        req = request_pb2.Request(
            handle=int(handle),
            request_id=str(request_id)[:128],
            prompt_tokens=prompt_tokens,
            streaming=bool(streaming),
        )
        if encoder_input_token_ids is not None:
            req.encoder_input_tokens.extend(_to_token_list(encoder_input_token_ids))

        if sampling_params is not None:
            self._populate_sampling(req, sampling_params)
            self._populate_stop(req, sampling_params)
            self._populate_output(req, sampling_params)
            self._populate_guided(req, sampling_params)
            self._populate_processors(req, sampling_params)
        else:
            req.stop.end_id = self._resolve_end_id(None)
            if self._default_pad_id is not None:
                req.stop.pad_id = int(self._default_pad_id)

        if lora_request is not None:
            req.lora.adapter_id = int(getattr(lora_request, "lora_int_id", 0))
            req.lora.name = str(getattr(lora_request, "lora_name", ""))
            req.lora.path = str(getattr(lora_request, "lora_path", ""))
            src = str(getattr(lora_request, "lora_ckpt_source", "hf")).lower()
            req.lora.format = (
                common_pb2.LORA_FORMAT_NEMO if src == "nemo" else common_pb2.LORA_FORMAT_HF
            )

        self._populate_scheduling(req, scheduling_params, conversation_params, priority)
        self._populate_kv(req, cache_salt, kv_cache_retention_config, kv_hints)
        self._populate_trace(req, trace_headers)
        self._populate_disagg(req, disaggregated_params)
        self._populate_multimodal(req, multimodal_params, aux_buffers)
        return req, aux_buffers

    def _resolve_end_id(self, sp: Any) -> int:
        if sp is not None and getattr(sp, "end_id", None) is not None:
            return int(sp.end_id)
        if self._default_end_id is not None:
            return int(self._default_end_id)
        if (
            self._tokenizer is not None
            and getattr(self._tokenizer, "eos_token_id", None) is not None
        ):
            return int(self._tokenizer.eos_token_id)
        raise EngineCapabilityError(
            "Unable to resolve required stop.end_id from sampling_params, capabilities, or tokenizer",
            field="stop.end_id",
            code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        )

    def _populate_sampling(self, req: request_pb2.Request, sp: Any) -> None:
        s = req.sampling
        n = int(getattr(sp, "n", 1) or 1)
        best_of = getattr(sp, "best_of", None)
        use_beam = bool(getattr(sp, "use_beam_search", False))
        if use_beam:
            # Beam mode: num_sequences = 1, beam_width = best_of (or n), num_return_beams = n.
            beam_w = int(best_of or n or 1)
            s.num_sequences = 1
            s.beam_width = beam_w
            s.num_return_beams = min(n, beam_w)
        else:
            # Sampling mode: engine generates best_of (or n) candidates; frontend selects top-n.
            s.num_sequences = int(best_of or n or 1)
            s.beam_width = 1

        for attr, field_name, cast in (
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
            ("prompt_ignore_length", "prompt_ignore_length", int),
            ("no_repeat_ngram_size", "no_repeat_ngram_size", int),
            ("length_penalty", "length_penalty", float),
            ("early_stopping", "early_stopping", int),
            ("beam_search_diversity_rate", "beam_search_diversity_rate", float),
        ):
            val = getattr(sp, attr, None)
            if val is not None:
                setattr(s, field_name, cast(val))

        raw_bias = getattr(sp, "logit_bias", None)
        if raw_bias is None:
            raw_bias = getattr(sp, "embedding_bias", None)
        for tok_id, bias in _extract_sparse_logit_bias(raw_bias):
            s.logit_bias.add(token_id=tok_id, bias=bias)

        lp_mode = getattr(sp, "logprobs_mode", None)
        if lp_mode is not None:
            mode_str = str(getattr(lp_mode, "value", lp_mode)).lower()
            if "processed" in mode_str:
                s.logprobs_mode = request_pb2.LOGPROBS_MODE_PROCESSED
            elif "raw" in mode_str:
                s.logprobs_mode = request_pb2.LOGPROBS_MODE_RAW

    def _populate_stop(self, req: request_pb2.Request, sp: Any) -> None:
        st = req.stop
        max_tokens = getattr(sp, "max_tokens", None)
        if max_tokens is not None:
            st.max_tokens = int(max_tokens)
        min_tokens = getattr(sp, "min_tokens", None)
        if min_tokens is not None:
            st.min_tokens = int(min_tokens)
        st.end_id = self._resolve_end_id(sp)
        pad_id = getattr(sp, "pad_id", None)
        if pad_id is None:
            pad_id = self._default_pad_id
        if pad_id is not None:
            st.pad_id = int(pad_id)
        st.ignore_eos = bool(getattr(sp, "ignore_eos", False))

        # Preserve both explicit stop_token_ids and tokenized stop strings in wire order.
        stop_seqs = _normalize_token_sequences(
            getattr(sp, "stop_token_ids", None),
            getattr(sp, "stop", None),
            self._tokenizer,
        )
        for seq in stop_seqs:
            st.sequences.add(tokens=seq)

        bad_seqs = _normalize_token_sequences(
            getattr(sp, "bad_token_ids", None),
            getattr(sp, "bad", None),
            self._tokenizer,
        )
        for seq in bad_seqs:
            st.bad_sequences.add(tokens=seq)

    def _populate_output(self, req: request_pb2.Request, sp: Any) -> None:
        out = req.output
        lp = getattr(sp, "logprobs", None)
        if lp is not None:
            out.logprobs = int(lp)
        plp = getattr(sp, "prompt_logprobs", None)
        if plp is not None:
            out.prompt_logprobs = int(plp)
        if getattr(sp, "return_context_logits", False):
            out.tensors.context_logits = True
        if getattr(sp, "return_generation_logits", False):
            out.tensors.generation_logits = True
        if getattr(sp, "return_encoder_output", False):
            out.tensors.encoder_output = True
        if getattr(sp, "return_perf_metrics", False):
            out.metrics.perf = True
        if getattr(sp, "return_perf_metrics_time_breakdown", False):
            out.metrics.time_breakdown = True

    def _populate_guided(self, req: request_pb2.Request, sp: Any) -> None:
        gp = getattr(sp, "guided_decoding", None)
        if gp is None:
            return
        if getattr(gp, "json", None) is not None:
            js = gp.json
            req.guided.json_schema = js if isinstance(js, str) else json.dumps(js)
        elif getattr(gp, "json_object", False):
            req.guided.json_object = True
        elif getattr(gp, "regex", None) is not None:
            req.guided.regex = str(gp.regex)
        elif getattr(gp, "grammar", None) is not None:
            req.guided.ebnf_grammar = str(gp.grammar)
        elif getattr(gp, "structural_tag", None) is not None:
            req.guided.structural_tag = str(gp.structural_tag)
        elif getattr(gp, "choice", None) is not None:
            req.guided.choice.choices.extend(str(c) for c in gp.choice)

    def _populate_processors(self, req: request_pb2.Request, sp: Any) -> None:
        tb = getattr(sp, "thinking_token_budget", None)
        if tb is None:
            tb = getattr(sp, "thinking_budget", None)
        if tb is not None and int(tb) >= 0:
            req.thinking_budget.budget = int(tb)
            for attr, field_name in (
                ("_thinking_start_tokens", "start_tokens"),
                ("_thinking_end_tokens", "end_tokens"),
            ):
                toks = getattr(sp, attr, None)
                if toks:
                    getattr(req.thinking_budget, field_name).extend(_to_token_list(toks))

        # Request-level arbitrary Python callables are forbidden over the language-neutral boundary.
        lp = getattr(sp, "logits_processor", None)
        if lp is not None:
            if isinstance(lp, str):
                req.logits_processors.append(lp)
            else:
                raise EngineCapabilityError(
                    "Per-request Python logits_processor callables are not supported over "
                    "trtllm.serve_engine.v1; register a named processor at engine startup.",
                    field="logits_processors",
                    code=common_pb2.ERROR_CODE_UNSUPPORTED,
                )
        extra_procs = getattr(sp, "logits_processors", None)
        if extra_procs:
            for item in extra_procs:
                if not isinstance(item, str):
                    raise EngineCapabilityError(
                        "logits_processors must contain registered processor names (strings).",
                        field="logits_processors",
                        code=common_pb2.ERROR_CODE_UNSUPPORTED,
                    )
                req.logits_processors.append(item)

    def _populate_scheduling(
        self,
        req: request_pb2.Request,
        scheduling_params: Any,
        conversation_params: Any,
        priority: Optional[float],
    ) -> None:
        if priority is not None:
            req.sched.priority = float(priority)
        if scheduling_params is not None:
            dp_rank = getattr(scheduling_params, "attention_dp_rank", None)
            if dp_rank is not None:
                req.sched.attention_dp_rank = int(dp_rank)
            dp_relax = getattr(scheduling_params, "attention_dp_relax", None)
            if dp_relax is not None:
                req.sched.attention_dp_relax = bool(dp_relax)
            hierarchy = getattr(scheduling_params, "agent_hierarchy", None)
            if hierarchy:
                for agent_type, node_id in hierarchy:
                    req.sched.agent_hierarchy.add(agent_type=str(agent_type), node_id=int(node_id))
        if conversation_params is not None:
            cid = getattr(conversation_params, "conversation_id", None)
            if cid:
                req.sched.conversation_id = str(cid)

    def _populate_kv(
        self,
        req: request_pb2.Request,
        cache_salt: Optional[str],
        retention_cfg: Any,
        kv_hints: Any,
    ) -> None:
        if cache_salt:
            req.kv.cache_salt = str(cache_salt)
        if retention_cfg is not None:
            req.kv.retention.decode_priority = int(
                getattr(retention_cfg, "decode_retention_priority", 35)
            )
            decode_dur = getattr(retention_cfg, "decode_duration_ms", None)
            if decode_dur is not None:
                req.kv.retention.decode_duration_ms = int(decode_dur)
            for r in getattr(retention_cfg, "token_range_retention_configs", ()) or ():
                entry = req.kv.retention.ranges.add(
                    token_start=int(r.token_start),
                    priority=int(r.priority),
                )
                if getattr(r, "token_end", None) is not None:
                    entry.token_end = int(r.token_end)
                if getattr(r, "duration_ms", None) is not None:
                    entry.duration_ms = int(r.duration_ms)
        if kv_hints is not None:
            req.kv.hints.protocol_version = str(getattr(kv_hints, "protocol_version", "0.1"))
            req.kv.hints.message_id = str(getattr(kv_hints, "message_id", ""))
            for act in getattr(kv_hints, "actions", ()) or ():
                payload = getattr(act, "payload", {})
                payload_bytes = (
                    payload
                    if isinstance(payload, bytes)
                    else json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
                )
                req.kv.hints.actions.add(
                    action_id=str(getattr(act, "action_id", "")),
                    action_type=str(getattr(act, "action_type", "")),
                    action_version=str(getattr(act, "action_version", "")),
                    payload=payload_bytes,
                )

    def _populate_trace(
        self, req: request_pb2.Request, trace_headers: Optional[Mapping[str, str]]
    ) -> None:
        if not trace_headers:
            return
        if "traceparent" in trace_headers:
            req.trace.traceparent = str(trace_headers["traceparent"])
        if "tracestate" in trace_headers:
            req.trace.tracestate = str(trace_headers["tracestate"])

    def _populate_disagg(self, req: request_pb2.Request, dp: Any) -> None:
        if dp is None:
            return
        req_type = str(getattr(dp, "request_type", "aggregated") or "aggregated").lower()
        req.phase = _PHASE_MAP.get(req_type, common_pb2.PHASE_AGGREGATED)
        if req.phase == common_pb2.PHASE_AGGREGATED:
            return
        orig_elapsed = getattr(dp, "orig_elapsed_s", None)
        if orig_elapsed is not None:
            req.queue_age_us = max(0, int(float(orig_elapsed) * 1_000_000))
        disagg_id = getattr(dp, "disagg_request_id", None)
        if disagg_id is not None:
            req.disagg.request_id = int(disagg_id)
        style = getattr(dp, "schedule_style", None)
        if style is not None:
            resolved_style = _resolve_schedule_style(style)
            if resolved_style != common_pb2.SCHEDULE_STYLE_UNSPECIFIED:
                req.disagg.schedule_style = resolved_style
        signed_b64 = getattr(dp, "signed_handoff_b64", None)
        if signed_b64:
            req.disagg.handoff.CopyFrom(decode_signed_handoff_b64(signed_b64))
            if not req.disagg.request_id:
                handoff_inner = disagg_pb2.KvHandoff()
                handoff_inner.ParseFromString(req.disagg.handoff.handoff_bytes)
                if handoff_inner.disagg_request_id:
                    req.disagg.request_id = int(handoff_inner.disagg_request_id)
        elif req.phase == common_pb2.PHASE_GENERATION_ONLY:
            handoff = disagg_pb2.KvHandoff(
                disagg_request_id=int(getattr(dp, "disagg_request_id", 0) or 0),
                ctx_engine_request_id=int(getattr(dp, "ctx_request_id", 0) or 0),
                ctx_endpoint=str(getattr(dp, "ctx_info_endpoint", "") or ""),
                first_gen_tokens=_to_token_list(getattr(dp, "first_gen_tokens", None)),
                draft_tokens=_to_token_list(getattr(dp, "draft_tokens", None)),
                schedule_style=req.disagg.schedule_style,
            )
            if getattr(dp, "ctx_dp_rank", None) is not None:
                handoff.ctx_dp_rank = int(dp.ctx_dp_rank)
            if getattr(dp, "opaque_state", None):
                handoff.opaque_state = bytes(dp.opaque_state)
            req.disagg.handoff.handoff_bytes = handoff.SerializeToString()

    def _populate_multimodal(
        self,
        req: request_pb2.Request,
        mm_params: Any,
        aux_buffers: list[bytes],
    ) -> None:
        if mm_params is None:
            return
        media_items = (
            mm_params.get("media")
            if isinstance(mm_params, Mapping)
            else getattr(mm_params, "media", None)
        )
        if media_items:
            req.mm.mode = request_pb2.MULTIMODAL_MODE_MEDIA
            modality_map = {
                "image": common_pb2.MODALITY_IMAGE,
                "video": common_pb2.MODALITY_VIDEO,
                "audio": common_pb2.MODALITY_AUDIO,
            }
            for item in media_items:
                m = req.mm.media.add(
                    modality=modality_map.get(
                        str(item.get("modality", "image")).lower(),
                        common_pb2.MODALITY_IMAGE,
                    )
                )
                if item.get("url"):
                    m.url = str(item["url"])
                elif item.get("data"):
                    m.data = bytes(item["data"])
                if item.get("mime_type"):
                    m.mime_type = str(item["mime_type"])
                if item.get("uuid"):
                    m.uuid = str(item["uuid"])
            return

        mm_data = (
            mm_params
            if isinstance(mm_params, Mapping)
            else getattr(mm_params, "multimodal_data", None)
        )
        if not isinstance(mm_data, Mapping) or not mm_data:
            return
        req.mm.mode = request_pb2.MULTIMODAL_MODE_PREPROCESSED
        for key, value in mm_data.items():
            if (hasattr(value, "detach") and hasattr(value, "cpu")) or isinstance(
                value, np.ndarray
            ):
                mi = req.mm.model_inputs.add(path=str(key))
                mi.tensor.CopyFrom(
                    encode_tensor_ref(
                        value,
                        aux_buffers=aux_buffers,
                        max_inline_bytes=self._max_inline_tensor_bytes,
                    )
                )
            elif isinstance(value, list) and value and all(isinstance(v, int) for v in value):
                mi = req.mm.model_inputs.add(path=str(key))
                mi.i64_list.values.extend(value)
            elif (
                isinstance(value, list)
                and value
                and all(isinstance(v, (int, float)) for v in value)
            ):
                mi = req.mm.model_inputs.add(path=str(key))
                mi.f64_list.values.extend(float(v) for v in value)


__all__ = ["RequestMapper"]
