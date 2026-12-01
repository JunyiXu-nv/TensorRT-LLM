# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frontend-owned post-processing pool: incremental detok, prefix-safe stops, hooks, and metrics."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional

from google.protobuf.json_format import MessageToDict

from tensorrt_llm.contracts.serve_engine.v1 import common_pb2, output_pb2

from .postprocessor_hook import apply_post_processor_hook


@dataclass(slots=True)
class PostprocStepVerdict:
    """Outcome of one frontend post-processing pass over a ``ProtoGenerationStream``."""

    should_cancel: bool = False
    cancel_reason: int = common_pb2.CANCEL_REASON_UNSPECIFIED
    force_done: bool = False


def _iter_text_stop_strings(sampling_params: Any) -> list[str]:
    if sampling_params is None:
        return []
    stop = getattr(sampling_params, "stop", None)
    if not stop:
        return []
    if isinstance(stop, str):
        return [stop] if stop else []
    return [s for s in stop if isinstance(s, str) and s]


def _longest_stop_prefix_hold(text: str, stop_strings: list[str]) -> int:
    """Return length of the longest trailing suffix of ``text`` that is a proper prefix of any stop string."""
    max_hold = 0
    for stop in stop_strings:
        limit = min(len(text), len(stop) - 1)
        for k in range(limit, max_hold, -1):
            if text.endswith(stop[:k]):
                max_hold = k
                break
    return max_hold


def _find_earliest_stop(text: str, stop_strings: list[str]) -> tuple[int, Optional[str]]:
    best_pos = -1
    best_stop: Optional[str] = None
    for stop_str in stop_strings:
        pos = text.find(stop_str)
        if pos != -1 and (best_pos == -1 or pos < best_pos):
            best_pos = pos
            best_stop = stop_str
    return best_pos, best_stop


def _apply_detok_and_stop(
    out: Any,
    *,
    tokenizer: Any,
    sampling_params: Any,
    streaming: bool,
    is_final: bool,
    stop_index: int,
    has_hook: bool,
) -> tuple[bool, bool]:
    """Run detokenization and prefix-safe stop-string truncation on one sequence output.

    Returns ``(matched_text_stop, seq_finished)``.
    """
    detok = (
        bool(getattr(sampling_params, "detokenize", True)) if sampling_params is not None else True
    )
    if not (detok or has_hook) or tokenizer is None:
        return False, is_final

    skip_special = (
        bool(getattr(sampling_params, "skip_special_tokens", True))
        if sampling_params is not None
        else True
    )
    spaces_between = (
        bool(getattr(sampling_params, "spaces_between_special_tokens", True))
        if sampling_params is not None
        else True
    )
    use_beam = (
        bool(getattr(sampling_params, "use_beam_search", False))
        if sampling_params is not None
        else False
    )
    prev_raw = getattr(out, "_raw_text", out.text)
    trimmed = len(out.token_ids) < out._last_token_ids_len
    use_inc = (
        streaming and not use_beam and not trimmed and hasattr(tokenizer, "decode_incrementally")
    )
    if use_inc:
        interval = (
            int(getattr(sampling_params, "_stream_interval", 1) or 1)
            if sampling_params is not None
            else 1
        )
        raw_text, out._incremental_states = tokenizer.decode_incrementally(
            out.token_ids_diff,
            prev_text=prev_raw,
            states=out._incremental_states,
            flush=is_final,
            stream_interval=interval,
            skip_special_tokens=skip_special,
            spaces_between_special_tokens=spaces_between,
        )
    else:
        raw_text = tokenizer.decode(
            out.token_ids,
            skip_special_tokens=skip_special,
            spaces_between_special_tokens=spaces_between,
        )
        if trimmed:
            out._incremental_states = None

    out._raw_text = raw_text
    stop_strings = _iter_text_stop_strings(sampling_params)
    include_stop = (
        bool(getattr(sampling_params, "include_stop_str_in_output", False))
        if sampling_params is not None
        else False
    )

    # Engine-reported token-level stop_index maps directly to stop_strings[stop_index].
    if stop_index >= 0 and stop_index < len(stop_strings):
        stop_str = stop_strings[stop_index]
        pos = raw_text.find(stop_str)
        if pos != -1:
            out.text = raw_text[: pos + (len(stop_str) if include_stop else 0)]
        else:
            out.text = raw_text
        out.finish_reason = "stop"
        out.stop_reason = stop_str
        return False, True

    # Earliest text-level stop match across all configured stop strings.
    best_pos, best_stop = _find_earliest_stop(raw_text, stop_strings)
    if best_stop is not None:
        out.text = raw_text[: best_pos + (len(best_stop) if include_stop else 0)]
        out.finish_reason = "stop"
        out.stop_reason = best_stop
        return True, True

    # Hold back any trailing partial stop-string prefix while streaming so SSE never leaks it.
    if streaming and not is_final and stop_strings:
        hold = _longest_stop_prefix_hold(raw_text, stop_strings)
        out.text = raw_text[:-hold] if hold else raw_text
    else:
        out.text = raw_text

    return False, is_final


def extract_final_metrics(final_info: output_pb2.FinalInfo) -> dict[str, Any]:
    """Extract frontend usage, timing, decoding, and speculative stats from ``FinalInfo``."""
    metrics: dict[str, Any] = {}
    if final_info.HasField("usage"):
        metrics["usage"] = {
            "prompt_tokens": int(final_info.usage.prompt_tokens),
            "completion_tokens": int(final_info.usage.completion_tokens),
            "cached_tokens": int(final_info.usage.cached_tokens),
        }
    if final_info.HasField("timing"):
        metrics["timing"] = MessageToDict(final_info.timing, preserving_proto_field_name=True)
    if final_info.HasField("decoding"):
        metrics["decoding"] = {
            "decoding_iter": int(final_info.decoding.decoding_iter),
            "avg_decoded_tokens_per_iter": float(final_info.decoding.avg_decoded_tokens_per_iter),
        }
    if final_info.HasField("spec"):
        metrics["spec"] = {
            "total_drafted": int(final_info.spec.total_drafted),
            "total_accepted": int(final_info.spec.total_accepted),
            "drafted_per_pos": list(final_info.spec.drafted_per_pos),
            "accepted_per_pos": list(final_info.spec.accepted_per_pos),
        }
    return metrics


def select_best_of_outputs(outputs: list[Any], sampling_params: Any) -> list[Any]:
    """Select top ``n`` sequences by ``cumulative_logprob`` when ``best_of > n``."""
    if sampling_params is None:
        return outputs
    n = int(getattr(sampling_params, "n", len(outputs)) or len(outputs))
    best_of = getattr(sampling_params, "best_of", None)
    if best_of is None or int(best_of) <= n or len(outputs) <= n:
        return outputs
    ranked = sorted(
        outputs,
        key=lambda o: float("-inf")
        if o.cumulative_logprob is None
        else float(o.cumulative_logprob),
        reverse=True,
    )
    selected = ranked[:n]
    for idx, item in enumerate(selected):
        item.index = idx
    return selected


class FrontendPostprocPool:
    """Handle-sharded frontend post-processing executor (detok, prefix-safe stops, hooks, metrics)."""

    def __init__(self, *, num_workers: int = 0) -> None:
        self._num_workers = max(0, int(num_workers))
        self._shards: list[ThreadPoolExecutor] = [
            ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"frontend_postproc_{i}")
            for i in range(self._num_workers)
        ]

    @property
    def num_workers(self) -> int:
        return self._num_workers

    def _run_step(
        self,
        stream: Any,
        out: Any,
        *,
        is_final: bool,
        is_request_done: bool,
        stop_index: int,
    ) -> PostprocStepVerdict:
        hook = getattr(stream, "_post_processor_hook", None)
        matched_text_stop, _ = _apply_detok_and_stop(
            out,
            tokenizer=stream._tokenizer,
            sampling_params=stream.sampling_params,
            streaming=stream._streaming,
            is_final=is_final,
            stop_index=stop_index,
            has_hook=hook is not None,
        )
        verdict = PostprocStepVerdict()
        if matched_text_stop and not is_final:
            all_seqs_finished = all(o.finish_reason is not None for o in stream.outputs)
            if all_seqs_finished:
                verdict.should_cancel = True
                verdict.cancel_reason = common_pb2.CANCEL_REASON_STOP_STRING
                verdict.force_done = True

        if hook is not None:
            # Ensure hooks inspecting result._done see the accurate final flag for this step,
            # while restoring prev_done on exception so stream.fail() always wakes waiters.
            prev_done = getattr(stream, "_done", False)
            if is_request_done or verdict.force_done:
                stream._done = True
            prev_reason = getattr(
                stream, "_default_abort_reason", common_pb2.CANCEL_REASON_CLIENT_DISCONNECTED
            )
            stream._default_abort_reason = common_pb2.CANCEL_REASON_POSTPROC_TERMINATE
            try:
                apply_post_processor_hook(hook, stream, streaming=stream._streaming)
                # Keep _raw_text synced with hook-filtered text so suppressed chunks never resurface.
                out._raw_text = out.text
            except Exception:
                stream._done = prev_done
                raise
            finally:
                stream._default_abort_reason = prev_reason
                if not getattr(stream, "_aborted", False) and not (
                    is_request_done or verdict.force_done
                ):
                    stream._done = prev_done
            if getattr(stream, "_aborted", False) or (
                getattr(stream, "_done", False) and not is_request_done
            ):
                verdict.should_cancel = True
                verdict.cancel_reason = common_pb2.CANCEL_REASON_POSTPROC_TERMINATE
                verdict.force_done = True
        return verdict

    def process_sequence(
        self,
        stream: Any,
        out: Any,
        *,
        is_final: bool,
        is_request_done: bool = False,
        stop_index: int = -1,
    ) -> PostprocStepVerdict:
        if not self._shards:
            return self._run_step(
                stream,
                out,
                is_final=is_final,
                is_request_done=is_request_done,
                stop_index=stop_index,
            )
        shard = self._shards[int(stream.id) % len(self._shards)]
        return shard.submit(
            self._run_step,
            stream,
            out,
            is_final=is_final,
            is_request_done=is_request_done,
            stop_index=stop_index,
        ).result()

    async def aprocess_sequence(
        self,
        stream: Any,
        out: Any,
        *,
        is_final: bool,
        is_request_done: bool = False,
        stop_index: int = -1,
    ) -> PostprocStepVerdict:
        """Async variant that never blocks the shared asyncio reader loop."""
        if not self._shards:
            return self._run_step(
                stream,
                out,
                is_final=is_final,
                is_request_done=is_request_done,
                stop_index=stop_index,
            )
        shard = self._shards[int(stream.id) % len(self._shards)]
        fut = shard.submit(
            self._run_step,
            stream,
            out,
            is_final=is_final,
            is_request_done=is_request_done,
            stop_index=stop_index,
        )
        return await asyncio.wrap_future(fut)

    def close(self) -> None:
        for shard in self._shards:
            shard.shutdown(wait=True)
        self._shards.clear()


__all__ = [
    "FrontendPostprocPool",
    "PostprocStepVerdict",
    "extract_final_metrics",
    "select_best_of_outputs",
]
