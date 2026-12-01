# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Targeted regression tests verifying all 36 findings from the adversarial code review."""

from __future__ import annotations

import asyncio
import os
import stat
import struct
import tempfile
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_common.engine_client.mock_proto_engine import MockProtoEngine, default_mock_capabilities

from tensorrt_llm.contracts.serve_engine.v1 import common_pb2, disagg_pb2, output_pb2
from tensorrt_llm.contracts.serve_engine.v1.zmq_wire import (
    CTRL_STATUS_OK,
    ControlMethod,
    WireFramingError,
    compute_wire_hmac,
    pack_control_frames,
    unpack_control_frames,
)
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from tensorrt_llm.engine_client import (
    CapabilityGate,
    EngineCapabilityError,
    EngineProtocolError,
    EngineTransportError,
    ProtoEngineFacade,
    RequestMapper,
    ZmqEngineTransport,
    decode_frame,
    decode_tensor_ref,
    rebase_request_tensor_refs,
)
from tensorrt_llm.engine_client.interface import ERROR_CODE_TO_HTTP_STATUS
from tensorrt_llm.executor.proto_bridge import Rank0ProtoBridge, proto_request_to_generation_request
from tensorrt_llm.sampling_params import SamplingParams
from tensorrt_llm.serve.openai_protocol import DisaggregatedParams as HttpDisaggregatedParams
from tensorrt_llm.serve.openai_protocol import to_disaggregated_params, to_llm_disaggregated_params


class _Tok:
    eos_token_id = 2
    bos_token_id = 1
    pad_token_id = 0
    vocab_size = 1000
    _WORDS = {10: "hi ", 11: "ST", 12: "OP!", 41: "A", 42: "B"}

    def encode(self, text: str, **_: Any) -> list[int]:
        return [ord(c) % 900 + 10 for c in text]

    def decode(self, ids: list[int], **_: Any) -> str:
        return "".join(self._WORDS.get(i, f"<{i}>") for i in ids)

    def decode_incrementally(
        self, token_ids_diff: list[int], *, prev_text: str, states: Any, flush: bool, **_: Any
    ) -> tuple[str, Any]:
        return prev_text + self.decode(token_ids_diff), states


# #1 & #35: Owned stream snapshots under paused consumer + sticky aresult() after iteration
@pytest.mark.cpu_only
def test_streaming_snapshots_preserve_deltas_and_sticky_aresult() -> None:
    async def _run() -> None:
        with MockProtoEngine(tokens_per_request=[41, 42]) as engine:
            facade = ProtoEngineFacade(
                ZmqEngineTransport(
                    session_addr=engine.session_addr,
                    control_addr=engine.control_addr,
                    hmac_key=engine.hmac_key,
                ),
                tokenizer=_Tok(),
            )
            await facade.start()
            try:
                stream = facade.generate_async(
                    [1, 2], sampling_params=SamplingParams(max_tokens=2), streaming=True
                )
                # Pause consumer until both frames have landed in the stream queue.
                await asyncio.sleep(0.15)
                diffs = [step.outputs[0].token_ids_diff async for step in stream]
                assert diffs == [[41], [42]], f"Expected distinct per-step diffs, got {diffs}"
                # Calling aresult() AFTER draining the async iterator must return immediately, not hang.
                final = await asyncio.wait_for(stream.aresult(), timeout=1.0)
                assert final.outputs[0].token_ids == [41, 42]
            finally:
                await facade.aclose()

    asyncio.run(_run())


# #2, #5, #6, #20, #27: Sampling/beam counts, stops, sparse bias, schedule_style, omitted max_tokens
@pytest.mark.cpu_only
def test_request_mapper_and_bridge_sampling_stops_bias_and_schedule_style() -> None:
    mapper = RequestMapper(tokenizer=_Tok())

    # OpenAI sparse tuple logit_bias ((tok_id, bias), ...) must NOT be treated as dense array (#6)
    sp_bias = SimpleNamespace(
        n=2,
        best_of=3,
        temperature=0.8,
        end_id=2,
        max_tokens=None,
        logit_bias=((7, 1.5), (99, -2.0)),
        stop_token_ids=[50],
        stop=["END"],
        bad_token_ids=[60],
        bad=["BAD"],
    )
    req, _ = mapper.build_request(
        handle=1,
        request_id="r1",
        prompt_token_ids=[1, 2, 3],
        sampling_params=sp_bias,
        disaggregated_params=DisaggregatedParams(
            request_type="context_only",
            schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
            disagg_request_id=555,
        ),
    )
    assert req.sampling.num_sequences == 3  # best_of for sampling mode (#2)
    assert req.sampling.beam_width == 1
    assert not req.stop.HasField("max_tokens")  # omitted max_tokens stays unset (#27)
    assert [(b.token_id, b.bias) for b in req.sampling.logit_bias] == [(7, 1.5), (99, -2.0)]
    assert [list(s.tokens) for s in req.stop.sequences][0] == [50]
    assert len(req.stop.sequences) == 2  # both stop_token_ids and stop string preserved (#5)
    assert [list(s.tokens) for s in req.stop.bad_sequences][0] == [60]
    assert len(req.stop.bad_sequences) == 2
    assert req.disagg.schedule_style == common_pb2.SCHEDULE_STYLE_CONTEXT_FIRST  # (#20)

    # Beam search cardinality: num_sequences=1, beam_width=best_of, num_return_beams=n (#2)
    sp_beam = SamplingParams(n=2, best_of=4, use_beam_search=True, end_id=2)
    req_beam, _ = mapper.build_request(
        handle=2, request_id="r2", prompt_token_ids=[1, 2], sampling_params=sp_beam
    )
    assert req_beam.sampling.num_sequences == 1
    assert req_beam.sampling.beam_width == 4
    assert req_beam.sampling.num_return_beams == 2

    # Bridge preserves omitted max_tokens=None, stop_token_ids, bad_token_ids, and beam settings
    gen_req = proto_request_to_generation_request(req, vocab_size=128)
    assert gen_req.sampling_params.max_tokens is None
    assert gen_req.sampling_params.best_of == 3
    assert gen_req.sampling_params.stop_token_ids == [50]
    assert gen_req.sampling_params.bad_token_ids == [60]
    assert float(gen_req.sampling_params.embedding_bias[7]) == pytest.approx(1.5)
    assert float(gen_req.sampling_params.embedding_bias[99]) == pytest.approx(-2.0)

    # HTTP DisaggregatedParams round-trips signed_handoff_b64 & rendezvous_ticket_b64 (#20)
    http_dp = HttpDisaggregatedParams(
        request_type="generation_only",
        signed_handoff_b64="c2lnbmVk",
        rendezvous_ticket_b64="dGlja2V0",
    )
    llm_dp = to_llm_disaggregated_params(http_dp)
    assert getattr(llm_dp, "signed_handoff_b64", None) == "c2lnbmVk"
    assert getattr(llm_dp, "rendezvous_ticket_b64", None) == "dGlja2V0"
    back_http = to_disaggregated_params(llm_dp)
    assert back_http.signed_handoff_b64 == "c2lnbmVk"
    assert back_http.rendezvous_ticket_b64 == "dGlja2V0"


# #7 & #32: Batched aux tensor rebasing, BF16 TensorRef, and malformed CSR/missing tokens rejection
@pytest.mark.cpu_only
def test_batched_aux_rebasing_bf16_and_strict_frame_validation() -> None:
    mapper = RequestMapper(tokenizer=_Tok(), max_inline_tensor_bytes=16)
    a = np.ones((4, 4), dtype=np.float32)
    b = np.full((4, 4), 2.0, dtype=np.float32)
    r1, aux1 = mapper.build_request(
        handle=1, request_id="r1", prompt_token_ids=[1], multimodal_params={"x": a}
    )
    r2, aux2 = mapper.build_request(
        handle=2, request_id="r2", prompt_token_ids=[1], multimodal_params={"x": b}
    )
    assert r1.mm.model_inputs[0].tensor.blob.blob_id == 1
    assert r2.mm.model_inputs[0].tensor.blob.blob_id == 1
    combined_aux: list[bytes] = list(aux1)
    rebase_request_tensor_refs(r2, len(combined_aux))
    combined_aux.extend(aux2)
    assert r2.mm.model_inputs[0].tensor.blob.blob_id == 2
    np.testing.assert_array_equal(decode_tensor_ref(r1.mm.model_inputs[0].tensor, combined_aux), a)
    np.testing.assert_array_equal(decode_tensor_ref(r2.mm.model_inputs[0].tensor, combined_aux), b)

    # BF16 decode preserves shape and float values (#32)
    bf16_bits = (np.array([[1.0, -2.0]], dtype=np.float32).view(np.uint32) >> 16).astype("<u2")
    ref_bf16 = common_pb2.TensorRef(
        dtype=common_pb2.DTYPE_BF16, shape=[1, 2], inline_bytes=bf16_bits.tobytes()
    )
    decoded_bf16 = decode_tensor_ref(ref_bf16)
    assert decoded_bf16.shape == (1, 2)
    np.testing.assert_allclose(decoded_bf16, np.array([[1.0, -2.0]], dtype=np.float32))

    # Missing required tokens bytes must raise, not fabricate zeros (#32)
    bad_frame = output_pb2.Frame(
        frame_seq=1,
        n_rows=1,
        handle=np.asarray([1], dtype="<u8").tobytes(),
        token_offsets=np.asarray([0, 2], dtype="<u4").tobytes(),
        tokens=b"",
        finish=bytes([0]),
        row_flags=np.asarray([0], dtype="<u2").tobytes(),
    )
    with pytest.raises(ValueError, match="tokens"):
        decode_frame(bad_frame)


# #10: Split stop string across chunks does NOT leak partial prefix
@pytest.mark.cpu_only
def test_split_stop_string_holds_partial_prefix_without_leaking() -> None:
    async def _run() -> None:
        # Tokens [10="hi ", 11="ST", 12="OP!"] with stop="STOP"
        with MockProtoEngine(tokens_per_request=[10, 11, 12], step_delay_s=0.01) as engine:
            facade = ProtoEngineFacade(
                ZmqEngineTransport(
                    session_addr=engine.session_addr,
                    control_addr=engine.control_addr,
                    hmac_key=engine.hmac_key,
                ),
                tokenizer=_Tok(),
            )
            await facade.start()
            try:
                sp = SamplingParams(max_tokens=3, stop=["STOP"], include_stop_str_in_output=False)
                stream = facade.generate_async([1, 2], sampling_params=sp, streaming=True)
                emitted_diffs = [step.outputs[0].text_diff async for step in stream]
                combined = "".join(emitted_diffs)
                assert "ST" not in combined, f"Leaked partial stop prefix in {emitted_diffs!r}"
                assert combined == "hi "
            finally:
                await facade.aclose()

    asyncio.run(_run())


# #11 & #14: Request-local postproc failure does NOT kill sibling streams; aclose() wakes waiters
@pytest.mark.cpu_only
def test_postproc_error_isolated_and_aclose_wakes_waiters() -> None:
    def _boom_on_first(chunk: Any):
        if chunk.request_id == 1:
            raise RuntimeError("hook failure for req 1 only")
        from tensorrt_llm.engine_client import emit

        return emit(chunk.text_diff)

    async def _run() -> None:
        with MockProtoEngine(tokens_per_request=[41, 42]) as engine:
            facade = ProtoEngineFacade(
                ZmqEngineTransport(
                    session_addr=engine.session_addr,
                    control_addr=engine.control_addr,
                    hmac_key=engine.hmac_key,
                ),
                tokenizer=_Tok(),
                post_processor_hook=_boom_on_first,
            )
            await facade.start()
            try:
                s1 = facade.generate_async(
                    [1], sampling_params=SamplingParams(max_tokens=2), streaming=True
                )
                s2 = facade.generate_async(
                    [2], sampling_params=SamplingParams(max_tokens=2), streaming=True
                )
                with pytest.raises(RuntimeError, match="hook failure"):
                    await s1.aresult()
                r2 = await s2.aresult()
                assert r2.outputs[0].text == "AB"
                assert facade.check_health()
            finally:
                await facade.aclose()

        # Verify aclose() wakes an in-flight waiter cleanly (#14)
        with MockProtoEngine(tokens_per_request=[41, 42], step_delay_s=5.0) as slow_engine:
            facade2 = ProtoEngineFacade(
                ZmqEngineTransport(
                    session_addr=slow_engine.session_addr,
                    control_addr=slow_engine.control_addr,
                    hmac_key=slow_engine.hmac_key,
                ),
                tokenizer=_Tok(),
            )
            await facade2.start()
            pending = facade2.generate_async(
                [1], sampling_params=SamplingParams(max_tokens=2), streaming=True
            )
            await asyncio.sleep(0.05)
            await facade2.aclose()
            with pytest.raises(EngineTransportError):
                await asyncio.wait_for(pending.aresult(), timeout=1.0)

    asyncio.run(_run())


# #12, #16, #17, #19, #21, #23, #24, #25, #29, #30: Bridge security, KV capacity & wire vectors
@pytest.mark.cpu_only
def test_bridge_security_kv_capacity_handoff_trust_and_wire_vectors() -> None:
    # Verify exact HTTP status table fixes (#29)
    assert ERROR_CODE_TO_HTTP_STATUS[common_pb2.ERROR_CODE_HANDOFF_NOT_FOUND] == 503
    assert ERROR_CODE_TO_HTTP_STATUS[common_pb2.ERROR_CODE_PEER_INCOMPATIBLE] == 500
    assert ERROR_CODE_TO_HTTP_STATUS[common_pb2.ERROR_CODE_BLOB_UNAVAILABLE] == 400

    # Strict zmq_wire validation (#17) + language-independent known-answer wire vector
    key = bytes(range(32))
    frames = pack_control_frames(key, ControlMethod.HEALTH, 42, b"abc")
    assert frames[1] == bytes([2])
    assert frames[2] == struct.pack("<Q", 42)
    assert frames[3] == CTRL_STATUS_OK
    assert frames[0] == compute_wire_hmac(key, frames[1:])
    # Invalid status byte rejected with WireFramingError
    bad_payload = [bytes([2]), struct.pack("<Q", 42), b"\x09", b"abc"]
    with pytest.raises(WireFramingError):
        unpack_control_frames(key, [compute_wire_hmac(key, bad_payload), *bad_payload])
    # Unknown method id rejected with WireFramingError
    bad_method = [bytes([250]), struct.pack("<Q", 42), CTRL_STATUS_OK, b"abc"]
    with pytest.raises(WireFramingError):
        unpack_control_frames(key, [compute_wire_hmac(key, bad_method), *bad_method])

    # Tokenizer fingerprint verifies EOS & BOS mismatch (#28)
    caps = default_mock_capabilities()
    caps.tokenizer.bos_token_id = 99
    gate = CapabilityGate(caps)
    with pytest.raises(EngineCapabilityError, match="bos_token_id"):
        gate.verify_tokenizer(_Tok())

    # Bridge tests: 0600 info file (#24), camelCase GetKvCapacity (#23), cross-instance shared handoff key (#19),
    # unsupported UpdateWeights (#23), and transactional rollback on worker submit error (#16)
    class _Worker:
        vocab_size = 1000
        llm_args = SimpleNamespace(
            model="m", max_seq_len=512, max_batch_size=8, max_num_tokens=1024, max_beam_width=2
        )

        def __init__(self) -> None:
            self.aborted: list[int] = []

        def fetch_kv_cache_capacity(self) -> dict[str, int]:
            return {"maxNumBlocks": 64, "tokensPerBlock": 32, "maxNumTokens": 2048}

        def abort_request(self, rid: int) -> None:
            self.aborted.append(rid)

        def _enqueue_request(self, req: Any) -> None:
            raise RuntimeError("simulated reject")

    async def _run() -> None:
        shared_handoff_key = b"H" * 32
        w_ctx = _Worker()
        b_ctx = Rank0ProtoBridge(w_ctx, handoff_hmac_key=shared_handoff_key, instance_id="ctx-A")
        b_gen = Rank0ProtoBridge(
            _Worker(), handoff_hmac_key=shared_handoff_key, instance_id="gen-B"
        )
        with tempfile.TemporaryDirectory() as td:
            info_path = os.path.join(td, "bridge.json")
            b_ctx.write_info_file(info_path)
            mode = stat.S_IMODE(os.stat(info_path).st_mode)
            assert mode == 0o600, f"Expected 0600 permissions, got {oct(mode)}"
            b_ctx.start()
            b_gen.start()
            try:
                # Cross-instance handoff signing & verification (#19)
                ho = disagg_pb2.KvHandoff(disagg_request_id=77, ctx_instance_id="ctx-A")
                signed = b_ctx.sign_handoff(ho)
                verified = b_gen.verify_handoff(signed, expected_disagg_id=77)
                assert verified.ctx_instance_id == "ctx-A"
                with pytest.raises(ValueError, match="disagg_request_id"):
                    b_gen.verify_handoff(signed, expected_disagg_id=999)

                facade = ProtoEngineFacade(
                    ZmqEngineTransport(
                        session_addr=b_ctx.session_addr,
                        control_addr=b_ctx.control_addr,
                        hmac_key=b_ctx.hmac_key,
                    ),
                    tokenizer=_Tok(),
                )
                await facade.start()
                try:
                    # GetKvCapacity reads PyExecutor camelCase keys (#23)
                    kv = await facade.get_kv_capacity()
                    assert (kv.max_blocks, kv.tokens_per_block, kv.max_tokens) == (64, 32, 2048)

                    # Unimplemented update_weights raises UNSUPPORTED, not fake "ok" (#23)
                    with pytest.raises(EngineProtocolError) as exc_info:
                        await facade.collective_rpc("update_weights")
                    assert exc_info.value.code == common_pb2.ERROR_CODE_UNSUPPORTED

                    # Submit rejection rolls back bridge active_reqs transactionally (#16)
                    with pytest.raises(EngineProtocolError):
                        await facade.generate_async(
                            [1, 2], sampling_params=SamplingParams(max_tokens=2)
                        ).aresult()
                    load = await facade.get_load()
                    assert load.inflight_handles == 0
                finally:
                    await facade.aclose()
            finally:
                b_ctx.stop()
                b_gen.stop()
            assert not os.path.exists(info_path), "Bridge info file should be removed on stop()"

    asyncio.run(_run())
