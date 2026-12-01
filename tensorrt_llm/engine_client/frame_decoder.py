# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero-copy columnar ``Frame`` decoder/builder and ``TensorRef`` helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from tensorrt_llm.contracts.serve_engine.v1 import common_pb2, output_pb2, request_pb2

NO_REPLACE_SENTINEL = 0xFFFFFFFF
NO_EXTRA_SENTINEL = 0xFFFFFFFF

_DTYPE_TO_NP: dict[int, Any] = {
    common_pb2.DTYPE_F32: np.dtype("<f4"),
    common_pb2.DTYPE_F16: np.dtype("<f2"),
    common_pb2.DTYPE_I64: np.dtype("<i8"),
    common_pb2.DTYPE_I32: np.dtype("<i4"),
    common_pb2.DTYPE_I16: np.dtype("<i2"),
    common_pb2.DTYPE_I8: np.dtype("i1"),
    common_pb2.DTYPE_U8: np.dtype("u1"),
    common_pb2.DTYPE_BOOL: np.dtype("bool"),
    common_pb2.DTYPE_F64: np.dtype("<f8"),
}

_NP_KIND_TO_DTYPE: dict[np.dtype, int] = {
    np.dtype("float32"): common_pb2.DTYPE_F32,
    np.dtype("float16"): common_pb2.DTYPE_F16,
    np.dtype("int64"): common_pb2.DTYPE_I64,
    np.dtype("int32"): common_pb2.DTYPE_I32,
    np.dtype("int16"): common_pb2.DTYPE_I16,
    np.dtype("int8"): common_pb2.DTYPE_I8,
    np.dtype("uint8"): common_pb2.DTYPE_U8,
    np.dtype("bool"): common_pb2.DTYPE_BOOL,
    np.dtype("float64"): common_pb2.DTYPE_F64,
}


@dataclass(slots=True)
class DecodedTokenLogprob:
    """Decoded per-token logprob entry reconstructed from CSR Frame columns."""

    sampled: Optional[float]
    rank: int = 0
    topk: list[tuple[int, float]] = field(default_factory=list)


@dataclass(slots=True)
class DecodedRow:
    """One row unpacked from a columnar ``output_pb2.Frame``."""

    handle: int
    seq: int
    tokens: list[int]
    finish: int
    row_flags: int
    stop_index: int = -1
    replace_from: int = NO_REPLACE_SENTINEL
    cum_logprob: Optional[float] = None
    decoding_iter: int = 0
    cached_tokens: int = 0
    logprobs: Optional[list[DecodedTokenLogprob]] = None
    extra: Optional[output_pb2.RowExtra] = None

    @property
    def is_first_row(self) -> bool:
        return bool(self.row_flags & common_pb2.ROW_FLAG_FIRST_ROW)

    @property
    def is_seq_final(self) -> bool:
        return bool(self.row_flags & common_pb2.ROW_FLAG_SEQ_FINAL)

    @property
    def is_request_done(self) -> bool:
        return bool(self.row_flags & common_pb2.ROW_FLAG_REQUEST_DONE)


@dataclass
class DecodedFrame:
    """Full decoded ``output_pb2.Frame`` (owned Python lists; never pins the raw frame bytes)."""

    frame_seq: int
    iter_first: int
    iter_last: int
    emit_time_ns: int
    rows: list[DecodedRow]
    acks: list[common_pb2.SubmitAck]
    iteration_stats: list[Any]
    lora_set_changed: list[common_pb2.LoraSetChanged]
    aux_buffers: list[bytes] = field(default_factory=list)


def _unpack_col(
    buf: bytes,
    *,
    dtype: str,
    expected_len: int,
    name: str,
    optional: bool = False,
    default_value: Any = 0,
) -> list[Any]:
    if not buf:
        if optional or expected_len == 0:
            return [default_value] * expected_len
        raise ValueError(f"Frame column {name!r} is required for {expected_len} elements")
    dt = np.dtype(dtype)
    expected_bytes = expected_len * dt.itemsize
    if len(buf) != expected_bytes:
        raise ValueError(
            f"Frame column {name!r} byte length {len(buf)} != expected {expected_bytes} "
            f"({expected_len} x {dt.itemsize})"
        )
    return np.frombuffer(buf, dtype=dt).tolist()


def decode_frame(
    frame: output_pb2.Frame,
    aux_buffers: Optional[Sequence[bytes]] = None,
    *,
    max_rows: Optional[int] = None,
) -> DecodedFrame:
    """Decode a columnar ``output_pb2.Frame`` into owned per-row Python records."""
    n_rows = int(frame.n_rows)
    if max_rows is not None and n_rows > max_rows:
        raise ValueError(f"Frame n_rows={n_rows} exceeds limit {max_rows}")
    acks = list(frame.acks)
    stats = list(frame.iteration_stats)
    lora_deltas = list(frame.lora_set_changed)
    aux_list = list(aux_buffers) if aux_buffers else []

    if n_rows == 0:
        return DecodedFrame(
            frame_seq=frame.frame_seq,
            iter_first=frame.iter_first,
            iter_last=frame.iter_last,
            emit_time_ns=frame.emit_time_ns,
            rows=[],
            acks=acks,
            iteration_stats=stats,
            lora_set_changed=lora_deltas,
            aux_buffers=aux_list,
        )

    handles = _unpack_col(frame.handle, dtype="<u8", expected_len=n_rows, name="handle")
    seqs = _unpack_col(frame.seq, dtype="<u4", expected_len=n_rows, name="seq", optional=True)
    token_offsets = _unpack_col(
        frame.token_offsets, dtype="<u4", expected_len=n_rows + 1, name="token_offsets"
    )
    if token_offsets[0] != 0:
        raise ValueError(f"Frame token_offsets[0] must be 0, got {token_offsets[0]}")
    for i in range(n_rows):
        if token_offsets[i] > token_offsets[i + 1]:
            raise ValueError(
                f"Non-monotonic token_offsets at {i}: {token_offsets[i]} > {token_offsets[i + 1]}"
            )
    n_tokens = int(token_offsets[-1])
    # Required whenever n_tokens > 0; never fabricate zeros for missing token bytes.
    tokens = _unpack_col(
        frame.tokens,
        dtype="<i4",
        expected_len=n_tokens,
        name="tokens",
        optional=(n_tokens == 0),
    )

    finishes = _unpack_col(frame.finish, dtype="<u1", expected_len=n_rows, name="finish")
    row_flags = _unpack_col(frame.row_flags, dtype="<u2", expected_len=n_rows, name="row_flags")
    stop_indices = _unpack_col(
        frame.stop_index,
        dtype="<i4",
        expected_len=n_rows,
        name="stop_index",
        optional=True,
        default_value=-1,
    )
    replace_froms = _unpack_col(
        frame.replace_from,
        dtype="<u4",
        expected_len=n_rows,
        name="replace_from",
        optional=True,
        default_value=NO_REPLACE_SENTINEL,
    )
    cum_logprobs = _unpack_col(
        frame.cum_logprob,
        dtype="<f8",
        expected_len=n_rows,
        name="cum_logprob",
        optional=True,
        default_value=math.nan,
    )
    decoding_iters = _unpack_col(
        frame.decoding_iter,
        dtype="<u4",
        expected_len=n_rows,
        name="decoding_iter",
        optional=True,
    )
    cached_tokens = _unpack_col(
        frame.cached_tokens,
        dtype="<u4",
        expected_len=n_rows,
        name="cached_tokens",
        optional=True,
    )
    extra_indices = _unpack_col(
        frame.extra_index,
        dtype="<u4",
        expected_len=n_rows,
        name="extra_index",
        optional=True,
        default_value=NO_EXTRA_SENTINEL,
    )

    has_lp = bool(frame.lp_sampled)
    lp_sampled: list[float] = []
    lp_rank: list[int] = []
    lp_topk_offsets: list[int] = []
    lp_topk_ids: list[int] = []
    lp_topk_lps: list[float] = []
    if has_lp:
        lp_sampled = _unpack_col(
            frame.lp_sampled, dtype="<f4", expected_len=n_tokens, name="lp_sampled"
        )
        lp_rank = _unpack_col(
            frame.lp_rank, dtype="<u4", expected_len=n_tokens, name="lp_rank", optional=True
        )
        lp_topk_offsets = _unpack_col(
            frame.lp_topk_offsets,
            dtype="<u4",
            expected_len=n_tokens + 1,
            name="lp_topk_offsets",
            optional=True,
        )
        if lp_topk_offsets[0] != 0:
            raise ValueError(f"Frame lp_topk_offsets[0] must be 0, got {lp_topk_offsets[0]}")
        for j in range(n_tokens):
            if lp_topk_offsets[j] > lp_topk_offsets[j + 1]:
                raise ValueError(
                    f"Non-monotonic lp_topk_offsets at {j}: "
                    f"{lp_topk_offsets[j]} > {lp_topk_offsets[j + 1]}"
                )
        total_topk = int(lp_topk_offsets[-1]) if lp_topk_offsets else 0
        lp_topk_ids = _unpack_col(
            frame.lp_topk_ids,
            dtype="<i4",
            expected_len=total_topk,
            name="lp_topk_ids",
            optional=(total_topk == 0),
        )
        lp_topk_lps = _unpack_col(
            frame.lp_topk_logprobs,
            dtype="<f4",
            expected_len=total_topk,
            name="lp_topk_logprobs",
            optional=(total_topk == 0),
        )

    extras = list(frame.extras)
    rows: list[DecodedRow] = []
    for i in range(n_rows):
        t0 = int(token_offsets[i])
        t1 = int(token_offsets[i + 1])
        row_tokens = tokens[t0:t1]

        row_lps: Optional[list[DecodedTokenLogprob]] = None
        if has_lp and t1 > t0:
            row_lps = []
            for tok_idx in range(t0, t1):
                s_val = lp_sampled[tok_idx]
                k0 = int(lp_topk_offsets[tok_idx])
                k1 = int(lp_topk_offsets[tok_idx + 1])
                topk_list = [(int(lp_topk_ids[k]), float(lp_topk_lps[k])) for k in range(k0, k1)]
                row_lps.append(
                    DecodedTokenLogprob(
                        sampled=None if math.isnan(s_val) else float(s_val),
                        rank=int(lp_rank[tok_idx]),
                        topk=topk_list,
                    )
                )
            if all(lp.sampled is None and not lp.topk for lp in row_lps):
                row_lps = None

        extra: Optional[output_pb2.RowExtra] = None
        ex_idx = int(extra_indices[i])
        if row_flags[i] & common_pb2.ROW_FLAG_HAS_EXTRA:
            if ex_idx >= len(extras):
                raise ValueError(f"extra_index[{i}]={ex_idx} out of range ({len(extras)})")
            extra = extras[ex_idx]

        cum_lp = cum_logprobs[i]
        rows.append(
            DecodedRow(
                handle=int(handles[i]),
                seq=int(seqs[i]),
                tokens=row_tokens,
                finish=int(finishes[i]),
                row_flags=int(row_flags[i]),
                stop_index=int(stop_indices[i]),
                replace_from=int(replace_froms[i]),
                cum_logprob=None if math.isnan(cum_lp) else float(cum_lp),
                decoding_iter=int(decoding_iters[i]),
                cached_tokens=int(cached_tokens[i]),
                logprobs=row_lps,
                extra=extra,
            )
        )

    return DecodedFrame(
        frame_seq=frame.frame_seq,
        iter_first=frame.iter_first,
        iter_last=frame.iter_last,
        emit_time_ns=frame.emit_time_ns,
        rows=rows,
        acks=acks,
        iteration_stats=stats,
        lora_set_changed=lora_deltas,
        aux_buffers=aux_list,
    )


class FrameBuilder:
    """Packs per-row output records into a columnar little-endian ``output_pb2.Frame``."""

    def __init__(
        self,
        *,
        frame_seq: int,
        iter_first: int = 0,
        iter_last: int = 0,
        emit_time_ns: int = 0,
    ) -> None:
        self._frame_seq = frame_seq
        self._iter_first = iter_first
        self._iter_last = iter_last
        self._emit_time_ns = emit_time_ns
        self._handles: list[int] = []
        self._seqs: list[int] = []
        self._token_offsets: list[int] = [0]
        self._tokens: list[int] = []
        self._finishes: list[int] = []
        self._row_flags: list[int] = []
        self._stop_indices: list[int] = []
        self._replace_froms: list[int] = []
        self._cum_logprobs: list[float] = []
        self._decoding_iters: list[int] = []
        self._cached_tokens: list[int] = []
        self._extra_indices: list[int] = []
        self._extras: list[output_pb2.RowExtra] = []
        self._has_any_lp = False
        self._lp_sampled: list[float] = []
        self._lp_rank: list[int] = []
        self._lp_topk_offsets: list[int] = [0]
        self._lp_topk_ids: list[int] = []
        self._lp_topk_lps: list[float] = []
        self._acks: list[common_pb2.SubmitAck] = []
        self._stats: list[Any] = []
        self._lora_deltas: list[common_pb2.LoraSetChanged] = []

    def add_ack(self, ack: common_pb2.SubmitAck) -> None:
        self._acks.append(ack)

    def add_iteration_stats(self, stat: Any) -> None:
        self._stats.append(stat)

    def add_lora_delta(self, delta: common_pb2.LoraSetChanged) -> None:
        self._lora_deltas.append(delta)

    def add_row(
        self,
        *,
        handle: int,
        tokens: Sequence[int],
        finish: int = common_pb2.FINISH_REASON_NOT_FINISHED,
        row_flags: int = 0,
        seq: int = 0,
        stop_index: int = -1,
        replace_from: int = NO_REPLACE_SENTINEL,
        cum_logprob: Optional[float] = None,
        decoding_iter: int = 0,
        cached_tokens: int = 0,
        logprobs: Optional[Sequence[DecodedTokenLogprob]] = None,
        extra: Optional[output_pb2.RowExtra] = None,
    ) -> None:
        tok_list = [int(t) for t in tokens]
        self._handles.append(int(handle))
        self._seqs.append(int(seq))
        self._tokens.extend(tok_list)
        self._token_offsets.append(len(self._tokens))
        self._finishes.append(int(finish))
        flags = int(row_flags)
        if extra is not None:
            flags |= common_pb2.ROW_FLAG_HAS_EXTRA
            self._extra_indices.append(len(self._extras))
            self._extras.append(extra)
        else:
            self._extra_indices.append(NO_EXTRA_SENTINEL)
        self._row_flags.append(flags)
        self._stop_indices.append(int(stop_index))
        self._replace_froms.append(int(replace_from))
        self._cum_logprobs.append(math.nan if cum_logprob is None else float(cum_logprob))
        self._decoding_iters.append(int(decoding_iter))
        self._cached_tokens.append(int(cached_tokens))

        if logprobs is not None:
            if len(logprobs) != len(tok_list):
                raise ValueError(
                    f"logprobs length {len(logprobs)} != tokens length {len(tok_list)}"
                )
            self._has_any_lp = True
            for lp in logprobs:
                self._lp_sampled.append(math.nan if lp.sampled is None else float(lp.sampled))
                self._lp_rank.append(int(lp.rank))
                for cand_id, cand_lp in lp.topk:
                    self._lp_topk_ids.append(int(cand_id))
                    self._lp_topk_lps.append(float(cand_lp))
                self._lp_topk_offsets.append(len(self._lp_topk_ids))
        else:
            for _ in tok_list:
                self._lp_sampled.append(math.nan)
                self._lp_rank.append(0)
                self._lp_topk_offsets.append(len(self._lp_topk_ids))

    def build(self) -> output_pb2.Frame:
        n_rows = len(self._handles)
        frame = output_pb2.Frame(
            frame_seq=self._frame_seq,
            iter_first=self._iter_first,
            iter_last=self._iter_last,
            emit_time_ns=self._emit_time_ns,
            n_rows=n_rows,
        )
        if self._acks:
            frame.acks.extend(self._acks)
        if self._stats:
            frame.iteration_stats.extend(self._stats)
        if self._lora_deltas:
            frame.lora_set_changed.extend(self._lora_deltas)
        if n_rows == 0:
            return frame

        frame.handle = np.asarray(self._handles, dtype="<u8").tobytes()
        if any(s != 0 for s in self._seqs):
            frame.seq = np.asarray(self._seqs, dtype="<u4").tobytes()
        frame.token_offsets = np.asarray(self._token_offsets, dtype="<u4").tobytes()
        if self._tokens:
            frame.tokens = np.asarray(self._tokens, dtype="<i4").tobytes()
        frame.finish = np.asarray(self._finishes, dtype="<u1").tobytes()
        frame.row_flags = np.asarray(self._row_flags, dtype="<u2").tobytes()
        if any(s != -1 for s in self._stop_indices):
            frame.stop_index = np.asarray(self._stop_indices, dtype="<i4").tobytes()
        if any(r != NO_REPLACE_SENTINEL for r in self._replace_froms):
            frame.replace_from = np.asarray(self._replace_froms, dtype="<u4").tobytes()
        if any(not math.isnan(c) for c in self._cum_logprobs):
            frame.cum_logprob = np.asarray(self._cum_logprobs, dtype="<f8").tobytes()
        if any(d != 0 for d in self._decoding_iters):
            frame.decoding_iter = np.asarray(self._decoding_iters, dtype="<u4").tobytes()
        if any(c != 0 for c in self._cached_tokens):
            frame.cached_tokens = np.asarray(self._cached_tokens, dtype="<u4").tobytes()
        if self._extras:
            frame.extra_index = np.asarray(self._extra_indices, dtype="<u4").tobytes()
            frame.extras.extend(self._extras)
        if self._has_any_lp:
            frame.lp_sampled = np.asarray(self._lp_sampled, dtype="<f4").tobytes()
            if any(r != 0 for r in self._lp_rank):
                frame.lp_rank = np.asarray(self._lp_rank, dtype="<u4").tobytes()
            if self._lp_topk_ids:
                frame.lp_topk_offsets = np.asarray(self._lp_topk_offsets, dtype="<u4").tobytes()
                frame.lp_topk_ids = np.asarray(self._lp_topk_ids, dtype="<i4").tobytes()
                frame.lp_topk_logprobs = np.asarray(self._lp_topk_lps, dtype="<f4").tobytes()
        return frame


def encode_tensor_ref(
    array: Any,
    *,
    aux_buffers: list[bytes],
    max_inline_bytes: int = 65536,
) -> common_pb2.TensorRef:
    """Encode a numpy array or torch tensor into a ``TensorRef`` (inline or aux ZMQ frame)."""
    if hasattr(array, "detach") and hasattr(array, "cpu"):
        # Handle torch.bfloat16 cleanly without losing BF16 representation.
        import torch

        if array.dtype == torch.bfloat16:
            raw = (
                array.detach().cpu().contiguous().view(torch.uint16).numpy().astype("<u2").tobytes()
            )
            shape = list(array.shape)
            pb_dtype = common_pb2.DTYPE_BF16
            return _build_tensor_ref(pb_dtype, shape, raw, aux_buffers, max_inline_bytes)
        array = array.detach().cpu().numpy()

    contiguous = np.ascontiguousarray(array)
    norm_dtype = np.dtype(contiguous.dtype.name)
    pb_dtype = _NP_KIND_TO_DTYPE.get(norm_dtype)
    if pb_dtype is None:
        raise ValueError(f"Unsupported tensor dtype for TensorRef: {contiguous.dtype!r}")
    le_dtype = _DTYPE_TO_NP[pb_dtype]
    raw = contiguous.astype(le_dtype, copy=False).tobytes()
    return _build_tensor_ref(pb_dtype, list(contiguous.shape), raw, aux_buffers, max_inline_bytes)


def _build_tensor_ref(
    pb_dtype: int,
    shape: list[int],
    raw: bytes,
    aux_buffers: list[bytes],
    max_inline_bytes: int,
) -> common_pb2.TensorRef:
    ref = common_pb2.TensorRef(dtype=pb_dtype, shape=shape)
    if len(raw) <= max_inline_bytes:
        ref.inline_bytes = raw
    else:
        idx = len(aux_buffers)
        aux_buffers.append(raw)
        # 1-based ZMQ auxiliary frame index carried in uint64 blob_id in Phase 1.
        ref.blob.blob_id = idx + 1
        ref.blob.size = len(raw)
    return ref


def rebase_request_tensor_refs(req: request_pb2.Request, aux_offset: int) -> None:
    """Rebase 1-based ``BlobLocation.blob_id`` indices when batching multiple requests."""
    if aux_offset <= 0 or not req.HasField("mm"):
        return
    for mi in req.mm.model_inputs:
        if mi.WhichOneof("value") == "tensor" and mi.tensor.WhichOneof("location") == "blob":
            if mi.tensor.blob.blob_id > 0:
                mi.tensor.blob.blob_id += aux_offset
    for emb in req.mm.embeddings:
        if emb.tensor.WhichOneof("location") == "blob" and emb.tensor.blob.blob_id > 0:
            emb.tensor.blob.blob_id += aux_offset
    for media in req.mm.media:
        if media.WhichOneof("source") == "blob" and media.blob.blob_id > 0:
            media.blob.blob_id += aux_offset


def decode_tensor_ref(
    ref: common_pb2.TensorRef,
    aux_buffers: Optional[Sequence[bytes]] = None,
) -> np.ndarray:
    """Decode a ``TensorRef`` back into a numpy array with strict dtype & shape checks."""
    which = ref.WhichOneof("location")
    if which == "inline_bytes":
        raw = ref.inline_bytes
    elif which == "blob" and ref.blob.blob_id > 0:
        idx = int(ref.blob.blob_id) - 1
        if aux_buffers is None or idx >= len(aux_buffers):
            raise ValueError(f"Missing ZMQ aux buffer index {idx}")
        raw = aux_buffers[idx]
        if ref.blob.size and len(raw) != int(ref.blob.size):
            raise ValueError(
                f"ZMQ aux buffer {idx} byte length {len(raw)} != declared size {ref.blob.size}"
            )
    else:
        raise ValueError(f"Unsupported TensorRef delivery kind: {which!r}")

    shape = tuple(int(d) for d in ref.shape)
    num_elems = 1
    for dim in shape:
        num_elems *= dim

    if ref.dtype == common_pb2.DTYPE_BF16:
        expected_bytes = num_elems * 2
        if len(raw) != expected_bytes:
            raise ValueError(
                f"BF16 TensorRef byte length {len(raw)} != expected {expected_bytes} for shape {shape}"
            )
        u16 = np.frombuffer(raw, dtype="<u2")
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return f32.reshape(shape).copy()

    np_dtype = _DTYPE_TO_NP.get(ref.dtype)
    if np_dtype is None:
        raise ValueError(f"Unsupported TensorRef dtype enum: {ref.dtype}")
    expected_bytes = num_elems * np_dtype.itemsize
    if len(raw) != expected_bytes:
        raise ValueError(
            f"TensorRef byte length {len(raw)} != expected {expected_bytes} "
            f"for dtype={ref.dtype} shape={shape}"
        )
    arr = np.frombuffer(raw, dtype=np_dtype).copy()
    return arr.reshape(shape)


__all__ = [
    "NO_EXTRA_SENTINEL",
    "NO_REPLACE_SENTINEL",
    "DecodedFrame",
    "DecodedRow",
    "DecodedTokenLogprob",
    "FrameBuilder",
    "decode_frame",
    "decode_tensor_ref",
    "encode_tensor_ref",
    "rebase_request_tensor_refs",
]
