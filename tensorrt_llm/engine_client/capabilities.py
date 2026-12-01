# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capability cache and synchronous pre-flight request gate for ``trtllm.serve_engine.v1``."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Optional

from tensorrt_llm.contracts.serve_engine.v1 import capabilities_pb2, common_pb2, request_pb2

from .interface import EngineCapabilityError

_GUIDED_ONEOF_TO_KIND: dict[str, int] = {
    "json_schema": capabilities_pb2.GUIDED_DECODING_KIND_JSON_SCHEMA,
    "json_object": capabilities_pb2.GUIDED_DECODING_KIND_JSON_OBJECT,
    "regex": capabilities_pb2.GUIDED_DECODING_KIND_REGEX,
    "ebnf_grammar": capabilities_pb2.GUIDED_DECODING_KIND_EBNF_GRAMMAR,
    "structural_tag": capabilities_pb2.GUIDED_DECODING_KIND_STRUCTURAL_TAG,
    "choice": capabilities_pb2.GUIDED_DECODING_KIND_CHOICE,
}

_TOKENIZER_FINGERPRINT_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
)


def compute_tokenizer_files_sha256(model_dir: str | Path) -> bytes:
    """Compute canonical SHA-256 across present tokenizer files in ``model_dir``."""
    base = Path(model_dir)
    if not base.is_dir():
        return b""
    h = hashlib.sha256()
    found = False
    for name in _TOKENIZER_FINGERPRINT_FILES:
        p = base / name
        if p.is_file():
            found = True
            h.update(name.encode("utf-8"))
            h.update(b"\x00")
            h.update(p.read_bytes())
    return h.digest() if found else b""


def _check_float_domain(
    value: float,
    domain: capabilities_pb2.FloatParamDomain,
    field: str,
) -> None:
    if math.isnan(value):
        raise EngineCapabilityError(
            f"{field} must not be NaN",
            field=field,
            code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
        )
    kind = domain.kind
    if kind == capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED:
        raise EngineCapabilityError(f"{field} is not supported by this engine", field=field)
    if kind == capabilities_pb2.PARAM_DOMAIN_KIND_ANY:
        return
    if kind == capabilities_pb2.PARAM_DOMAIN_KIND_RANGE:
        if domain.HasField("min_value"):
            if value < domain.min_value or (domain.min_exclusive and value == domain.min_value):
                op = ">" if domain.min_exclusive else ">="
                raise EngineCapabilityError(
                    f"{field}={value} must be {op} {domain.min_value}", field=field
                )
        if domain.HasField("max_value"):
            if value > domain.max_value or (domain.max_exclusive and value == domain.max_value):
                op = "<" if domain.max_exclusive else "<="
                raise EngineCapabilityError(
                    f"{field}={value} must be {op} {domain.max_value}", field=field
                )
        return
    if kind == capabilities_pb2.PARAM_DOMAIN_KIND_VALUES:
        if not any(math.isclose(value, v, rel_tol=1e-6, abs_tol=1e-9) for v in domain.values):
            raise EngineCapabilityError(
                f"{field}={value} not in allowed values {list(domain.values)}", field=field
            )
        return
    if kind == capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY:
        allowed = list(domain.values)
        if domain.HasField("default_value"):
            allowed.append(domain.default_value)
        if not allowed or not any(
            math.isclose(value, v, rel_tol=1e-6, abs_tol=1e-9) for v in allowed
        ):
            raise EngineCapabilityError(
                f"{field}={value} is no-effect-only (allowed: {allowed})", field=field
            )


def _check_int_domain(value: int, domain: Any, field: str) -> None:
    kind = domain.kind
    if kind == capabilities_pb2.PARAM_DOMAIN_KIND_UNSUPPORTED:
        raise EngineCapabilityError(f"{field} is not supported by this engine", field=field)
    if kind == capabilities_pb2.PARAM_DOMAIN_KIND_ANY:
        return
    if kind == capabilities_pb2.PARAM_DOMAIN_KIND_RANGE:
        if domain.HasField("min_value") and value < domain.min_value:
            raise EngineCapabilityError(
                f"{field}={value} must be >= {domain.min_value}", field=field
            )
        if domain.HasField("max_value") and value > domain.max_value:
            raise EngineCapabilityError(
                f"{field}={value} must be <= {domain.max_value}", field=field
            )
        return
    if kind == capabilities_pb2.PARAM_DOMAIN_KIND_VALUES:
        if value not in domain.values:
            raise EngineCapabilityError(
                f"{field}={value} not in allowed values {list(domain.values)}", field=field
            )
        return
    if kind == capabilities_pb2.PARAM_DOMAIN_KIND_NO_EFFECT_ONLY:
        allowed = list(domain.values)
        if domain.HasField("default_value"):
            allowed.append(domain.default_value)
        if value not in allowed:
            raise EngineCapabilityError(
                f"{field}={value} is no-effect-only (allowed: {allowed})", field=field
            )


class CapabilityGate:
    """Caches engine ``Capabilities`` and synchronously validates outgoing ``Request`` messages."""

    def __init__(self, capabilities: Optional[capabilities_pb2.Capabilities] = None) -> None:
        self._caps = capabilities or capabilities_pb2.Capabilities()
        self._loaded_loras: dict[int, common_pb2.LoraAdapterInfo] = {
            a.adapter_id: a for a in self._caps.lora.loaded
        }

    @property
    def capabilities(self) -> capabilities_pb2.Capabilities:
        return self._caps

    @property
    def loaded_loras(self) -> dict[int, common_pb2.LoraAdapterInfo]:
        return dict(self._loaded_loras)

    def update(self, capabilities: capabilities_pb2.Capabilities) -> None:
        self._caps = capabilities_pb2.Capabilities()
        self._caps.CopyFrom(capabilities)
        self._loaded_loras = {a.adapter_id: a for a in self._caps.lora.loaded}

    def apply_lora_delta(self, delta: common_pb2.LoraSetChanged) -> None:
        for adapter in delta.added:
            self._loaded_loras[adapter.adapter_id] = adapter
        for adapter_id in delta.removed:
            self._loaded_loras.pop(adapter_id, None)

    def verify_tokenizer(
        self,
        tokenizer: Any,
        *,
        model_dir: Optional[str] = None,
    ) -> None:
        """Verify local tokenizer against engine ``TokenizerFingerprint`` (CAP-02)."""
        fp = self._caps.tokenizer
        if fp.vocab_size:
            local_vocab = getattr(tokenizer, "vocab_size", None)
            if local_vocab is None and hasattr(tokenizer, "tokenizer"):
                local_vocab = getattr(tokenizer.tokenizer, "vocab_size", None)
            if local_vocab is not None and int(local_vocab) != int(fp.vocab_size):
                raise EngineCapabilityError(
                    f"Tokenizer vocab_size mismatch: frontend={local_vocab}, engine={fp.vocab_size}",
                    field="tokenizer.vocab_size",
                    code=common_pb2.ERROR_CODE_PEER_INCOMPATIBLE,
                )
        if fp.eos_token_ids:
            local_eos = getattr(tokenizer, "eos_token_id", None)
            if local_eos is None and hasattr(tokenizer, "tokenizer"):
                local_eos = getattr(tokenizer.tokenizer, "eos_token_id", None)
            if local_eos is not None and int(local_eos) not in set(fp.eos_token_ids):
                raise EngineCapabilityError(
                    f"Tokenizer eos_token_id mismatch: frontend={local_eos}, "
                    f"engine={list(fp.eos_token_ids)}",
                    field="tokenizer.eos_token_ids",
                    code=common_pb2.ERROR_CODE_PEER_INCOMPATIBLE,
                )
        if fp.HasField("bos_token_id"):
            local_bos = getattr(tokenizer, "bos_token_id", None)
            if local_bos is None and hasattr(tokenizer, "tokenizer"):
                local_bos = getattr(tokenizer.tokenizer, "bos_token_id", None)
            if local_bos is not None and int(local_bos) != int(fp.bos_token_id):
                raise EngineCapabilityError(
                    f"Tokenizer bos_token_id mismatch: frontend={local_bos}, engine={fp.bos_token_id}",
                    field="tokenizer.bos_token_id",
                    code=common_pb2.ERROR_CODE_PEER_INCOMPATIBLE,
                )
        if fp.files_sha256:
            resolved_dir = (
                model_dir
                or getattr(getattr(tokenizer, "tokenizer", None), "name_or_path", None)
                or getattr(tokenizer, "name_or_path", None)
            )
            if resolved_dir:
                local_sha = compute_tokenizer_files_sha256(resolved_dir)
                if local_sha and local_sha != bytes(fp.files_sha256):
                    raise EngineCapabilityError(
                        "Tokenizer files_sha256 mismatch between frontend and engine",
                        field="tokenizer.files_sha256",
                        code=common_pb2.ERROR_CODE_PEER_INCOMPATIBLE,
                    )

    def validate_request(self, req: request_pb2.Request) -> None:
        """Validate ``req`` synchronously against cached ``Capabilities``."""
        if not req.prompt_tokens:
            raise EngineCapabilityError(
                "prompt_tokens must be non-empty",
                field="prompt_tokens",
                code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            )
        if not req.HasField("stop") or not req.stop.HasField("end_id"):
            raise EngineCapabilityError(
                "stop.end_id is required",
                field="stop.end_id",
                code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            )

        max_seq_len = self._caps.model.max_seq_len
        if max_seq_len and len(req.prompt_tokens) > max_seq_len:
            raise EngineCapabilityError(
                f"prompt length {len(req.prompt_tokens)} exceeds model.max_seq_len {max_seq_len}",
                field="prompt_tokens",
                code=common_pb2.ERROR_CODE_CONTEXT_TOO_LONG,
            )

        if req.encoder_input_tokens and not self._caps.model.is_encoder_decoder:
            raise EngineCapabilityError(
                "encoder_input_tokens requires an encoder-decoder model",
                field="encoder_input_tokens",
            )

        self._validate_phase_and_disagg(req)
        self._validate_multimodal(req)
        self._validate_sampling(req)
        self._validate_output(req)
        self._validate_guided(req)
        self._validate_processors(req)
        self._validate_lora(req)
        self._validate_scheduling_and_kv(req)

    def _validate_phase_and_disagg(self, req: request_pb2.Request) -> None:
        phase = req.phase
        disagg = self._caps.disagg
        if disagg.phases and phase not in disagg.phases:
            raise EngineCapabilityError(
                f"phase={phase} is not supported by this engine",
                field="phase",
                code=common_pb2.ERROR_CODE_PHASE_NOT_SUPPORTED,
            )
        if phase == common_pb2.PHASE_AGGREGATED:
            if req.HasField("disagg"):
                raise EngineCapabilityError(
                    "disagg params must not be set on AGGREGATED requests",
                    field="disagg",
                    code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                )
            return

        if phase == common_pb2.PHASE_CONTEXT_ONLY:
            if req.disagg.schedule_style == common_pb2.SCHEDULE_STYLE_UNSPECIFIED:
                raise EngineCapabilityError(
                    "disagg.schedule_style is required for CONTEXT_ONLY requests",
                    field="disagg.schedule_style",
                    code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                )
            if disagg.schedule_styles and req.disagg.schedule_style not in disagg.schedule_styles:
                raise EngineCapabilityError(
                    f"disagg.schedule_style={req.disagg.schedule_style} not supported",
                    field="disagg.schedule_style",
                    code=common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                )
        elif phase == common_pb2.PHASE_GENERATION_ONLY:
            if not req.HasField("disagg") or not req.disagg.HasField("handoff"):
                raise EngineCapabilityError(
                    "disagg.handoff is required for GENERATION_ONLY requests",
                    field="disagg.handoff",
                    code=common_pb2.ERROR_CODE_HANDOFF_INVALID,
                )
            if disagg.max_handoff_bytes and (
                len(req.disagg.handoff.handoff_bytes) > disagg.max_handoff_bytes
            ):
                raise EngineCapabilityError(
                    "SignedHandoff exceeds disagg.max_handoff_bytes",
                    field="disagg.handoff",
                    code=common_pb2.ERROR_CODE_UNSUPPORTED_IN_DISAGG,
                )

    def _validate_multimodal(self, req: request_pb2.Request) -> None:
        if not req.HasField("mm") or req.mm.mode == request_pb2.MULTIMODAL_MODE_NONE:
            return
        mm_caps = self._caps.mm
        if req.mm.mode not in mm_caps.modes:
            raise EngineCapabilityError(
                f"Multimodal mode {req.mm.mode} is not supported by this engine",
                field="mm.mode",
            )
        if req.mm.mode == request_pb2.MULTIMODAL_MODE_MEDIA:
            if mm_caps.max_items and len(req.mm.media) > mm_caps.max_items:
                raise EngineCapabilityError(
                    f"mm.media count {len(req.mm.media)} exceeds max_items {mm_caps.max_items}",
                    field="mm.media",
                )
            if mm_caps.modalities:
                allowed_mod = set(mm_caps.modalities)
                for item in req.mm.media:
                    if item.modality not in allowed_mod:
                        raise EngineCapabilityError(
                            f"Multimodal modality {item.modality} is not supported",
                            field="mm.media.modality",
                        )
        if req.mm.embeddings and not mm_caps.precomputed_embeddings:
            raise EngineCapabilityError(
                "Precomputed multimodal embeddings are not supported by this engine",
                field="mm.embeddings",
            )

    def _validate_sampling(self, req: request_pb2.Request) -> None:
        if not req.HasField("sampling"):
            return
        sp = req.sampling
        sc = self._caps.sampling
        if sp.num_sequences and sc.max_num_sequences:
            if sp.num_sequences > sc.max_num_sequences:
                raise EngineCapabilityError(
                    f"sampling.num_sequences={sp.num_sequences} exceeds max {sc.max_num_sequences}",
                    field="sampling.num_sequences",
                )
        if sp.beam_width and self._caps.beam.max_beam_width:
            if sp.beam_width > self._caps.beam.max_beam_width:
                raise EngineCapabilityError(
                    f"sampling.beam_width={sp.beam_width} exceeds max {self._caps.beam.max_beam_width}",
                    field="sampling.beam_width",
                )
        if sp.beam_width > 1 and sp.num_sequences > 1:
            raise EngineCapabilityError(
                "sampling.num_sequences must be 1 when beam_width > 1",
                field="sampling.num_sequences",
                code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
            )
        for field_name in (
            "temperature",
            "top_p",
            "top_p_decay",
            "top_p_min",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
        ):
            if sp.HasField(field_name) and sc.HasField(field_name):
                _check_float_domain(
                    getattr(sp, field_name), getattr(sc, field_name), f"sampling.{field_name}"
                )
        for field_name in ("top_k", "top_p_reset_ids", "seed", "no_repeat_ngram_size"):
            if sp.HasField(field_name) and sc.HasField(field_name):
                _check_int_domain(
                    getattr(sp, field_name), getattr(sc, field_name), f"sampling.{field_name}"
                )
        if sp.logit_bias:
            if not sc.logit_bias.supported:
                raise EngineCapabilityError(
                    "sampling.logit_bias is not supported by this engine",
                    field="sampling.logit_bias",
                )
            if sc.logit_bias.max_entries and len(sp.logit_bias) > sc.logit_bias.max_entries:
                raise EngineCapabilityError(
                    f"sampling.logit_bias has {len(sp.logit_bias)} entries "
                    f"(max {sc.logit_bias.max_entries})",
                    field="sampling.logit_bias",
                )

    def _validate_output(self, req: request_pb2.Request) -> None:
        if not req.HasField("output"):
            return
        out = req.output
        lp_caps = self._caps.logprobs
        if out.HasField("logprobs"):
            if not lp_caps.HasField("max_top_k"):
                raise EngineCapabilityError(
                    "output.logprobs is not supported by this engine", field="output.logprobs"
                )
            if out.logprobs > lp_caps.max_top_k:
                raise EngineCapabilityError(
                    f"output.logprobs={out.logprobs} exceeds max_top_k={lp_caps.max_top_k}",
                    field="output.logprobs",
                )
        if out.HasField("prompt_logprobs"):
            if not lp_caps.prompt.supported:
                raise EngineCapabilityError(
                    "output.prompt_logprobs is not supported by this engine",
                    field="output.prompt_logprobs",
                )
            if out.prompt_logprobs > lp_caps.prompt.max_top_k:
                raise EngineCapabilityError(
                    f"output.prompt_logprobs={out.prompt_logprobs} exceeds max_top_k="
                    f"{lp_caps.prompt.max_top_k}",
                    field="output.prompt_logprobs",
                )

    def _validate_guided(self, req: request_pb2.Request) -> None:
        if not req.HasField("guided"):
            return
        which = req.guided.WhichOneof("kind")
        if not which:
            return
        kind_enum = _GUIDED_ONEOF_TO_KIND.get(which)
        if kind_enum is None or kind_enum not in self._caps.guided.kinds:
            raise EngineCapabilityError(
                f"guided.{which} is not supported by this engine",
                field=f"guided.{which}",
            )

    def _validate_processors(self, req: request_pb2.Request) -> None:
        if req.HasField("thinking_budget") and not self._caps.proc.thinking_budget:
            raise EngineCapabilityError(
                "thinking_budget is not supported by this engine", field="thinking_budget"
            )
        if req.logits_processors:
            registered = set(self._caps.proc.registered_names)
            for name in req.logits_processors:
                if name not in registered:
                    raise EngineCapabilityError(
                        f"logits_processor {name!r} is not registered on this engine",
                        field="logits_processors",
                    )

    def _validate_lora(self, req: request_pb2.Request) -> None:
        if not req.HasField("lora"):
            return
        if not self._caps.lora.supported:
            raise EngineCapabilityError("LoRA is not supported by this engine", field="lora")
        if not req.lora.HasField("path") and req.lora.adapter_id not in self._loaded_loras:
            raise EngineCapabilityError(
                f"LoRA adapter_id={req.lora.adapter_id} is not preloaded",
                field="lora.adapter_id",
                code=common_pb2.ERROR_CODE_LORA_NOT_LOADED,
            )

    def _validate_scheduling_and_kv(self, req: request_pb2.Request) -> None:
        if req.HasField("sched"):
            if req.sched.HasField("attention_dp_rank") and not self._caps.sched.dp_targeting:
                raise EngineCapabilityError(
                    "sched.attention_dp_rank is not supported by this engine",
                    field="sched.attention_dp_rank",
                )
            if req.sched.HasField("conversation_id") and not self._caps.sched.conversation_id:
                raise EngineCapabilityError(
                    "sched.conversation_id is not supported by this engine",
                    field="sched.conversation_id",
                )
        if req.HasField("kv"):
            if req.kv.HasField("cache_salt") and not self._caps.kv.cache_salt:
                raise EngineCapabilityError(
                    "kv.cache_salt is not supported by this engine",
                    field="kv.cache_salt",
                )
            if req.kv.HasField("retention") and not self._caps.kv.retention:
                raise EngineCapabilityError(
                    "kv.retention is not supported by this engine",
                    field="kv.retention",
                )


__all__ = ["CapabilityGate", "compute_tokenizer_files_sha256"]
