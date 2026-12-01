# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frontend disagg handoff helpers implementing ``DG-04`` / ``DG-60`` separation."""

from __future__ import annotations

import base64
from typing import Any, Optional

from tensorrt_llm.contracts.serve_engine.v1 import common_pb2, control_pb2, disagg_pb2, request_pb2

_TERMINAL_RELEASE_STATUSES = frozenset(
    {
        control_pb2.RELEASE_HANDOFF_STATUS_RELEASED,
        control_pb2.RELEASE_HANDOFF_STATUS_NOT_FOUND,
        control_pb2.RELEASE_HANDOFF_STATUS_PENDING_CANCELLED,
    }
)


def encode_signed_handoff_b64(signed: disagg_pb2.SignedHandoff) -> str:
    """Serialize a ``SignedHandoff`` envelope to opaque base64."""
    return base64.b64encode(signed.SerializeToString()).decode("ascii")


def decode_signed_handoff_b64(encoded: str) -> disagg_pb2.SignedHandoff:
    """Parse a base64-encoded ``SignedHandoff`` without modifying its bytes or MAC."""
    signed = disagg_pb2.SignedHandoff()
    signed.ParseFromString(base64.b64decode(encoded))
    return signed


def encode_rendezvous_ticket_b64(ticket: disagg_pb2.RendezvousTicket) -> str:
    return base64.b64encode(ticket.SerializeToString()).decode("ascii")


def decode_rendezvous_ticket_b64(encoded: str) -> disagg_pb2.RendezvousTicket:
    ticket = disagg_pb2.RendezvousTicket()
    ticket.ParseFromString(base64.b64decode(encoded))
    return ticket


def extract_handoff_key(signed_b64: str) -> tuple[str, int]:
    """Read only frontend-readable identity fields ``(ctx_instance_id, disagg_request_id)``."""
    signed = decode_signed_handoff_b64(signed_b64)
    handoff = disagg_pb2.KvHandoff()
    handoff.ParseFromString(signed.handoff_bytes)
    return handoff.ctx_instance_id, int(handoff.disagg_request_id)


def build_gen_disagg_params(
    signed_b64: str,
    *,
    schedule_style: int = common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST,
) -> request_pb2.DisaggParams:
    """Build generation-leg ``DisaggParams`` carrying the opaque ``SignedHandoff`` untouched."""
    signed = decode_signed_handoff_b64(signed_b64)
    _, disagg_req_id = extract_handoff_key(signed_b64)
    return request_pb2.DisaggParams(
        request_id=disagg_req_id,
        schedule_style=schedule_style,
        handoff=signed,
    )


class HandoffReleaseTracker:
    """Tracks in-flight ctx handoffs by composite key ``(ctx_instance_id, disagg_request_id)``.

    Entries are removed only after confirmed consumption or confirmed terminal release
    from ``ControlService.ReleaseHandoffs`` so transient RPC errors retain retries.
    """

    def __init__(self, facade: Any) -> None:
        self._facade = facade
        self._pending: set[tuple[str, int]] = set()

    @property
    def pending_keys(self) -> set[tuple[str, int]]:
        return set(self._pending)

    def register(self, signed_b64: str) -> tuple[str, int]:
        key = extract_handoff_key(signed_b64)
        self._pending.add(key)
        return key

    def mark_consumed(
        self, disagg_request_id: int, *, ctx_instance_id: Optional[str] = None
    ) -> None:
        rid = int(disagg_request_id)
        if ctx_instance_id is not None:
            self._pending.discard((ctx_instance_id, rid))
        else:
            self._pending = {k for k in self._pending if k[1] != rid}

    async def release(
        self, disagg_request_id: int, *, ctx_instance_id: Optional[str] = None
    ) -> Any:
        rid = int(disagg_request_id)
        if ctx_instance_id is not None:
            targets = [(ctx_instance_id, rid)]
        else:
            targets = [k for k in self._pending if k[1] == rid] or [("", rid)]
        resp = await self._facade.release_handoffs(targets)
        for item in getattr(resp, "results", ()):
            if int(item.status) in _TERMINAL_RELEASE_STATUSES:
                self._pending.discard((item.key.ctx_instance_id, int(item.key.disagg_request_id)))
        return resp

    async def release_all(self) -> Any:
        if not self._pending:
            return None
        targets = sorted(self._pending)
        resp = await self._facade.release_handoffs(targets)
        for item in getattr(resp, "results", ()):
            if int(item.status) in _TERMINAL_RELEASE_STATUSES:
                self._pending.discard((item.key.ctx_instance_id, int(item.key.disagg_request_id)))
        return resp


__all__ = [
    "HandoffReleaseTracker",
    "build_gen_disagg_params",
    "decode_rendezvous_ticket_b64",
    "decode_signed_handoff_b64",
    "encode_rendezvous_ticket_b64",
    "encode_signed_handoff_b64",
    "extract_handoff_key",
]
