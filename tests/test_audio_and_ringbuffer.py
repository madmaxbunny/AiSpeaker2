"""Tests for PreRollRingBuffer, 24kHz->16kHz resampling, chime synthesis, and Korean tokenization."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ai_speaker.audio.capture import PreRollRingBuffer
from ai_speaker.audio.playback import FlushableAudioPlayer, resample_pcm16, synthesize_chime
from ai_speaker.config import AudioConfig, WakeWordKeyword
from ai_speaker.wakeword.sherpa_kws import (
    build_keywords_file,
    decompose_hangul_jamo,
    format_korean_keyword_tokens,
    match_korean_wakeword,
)


def test_preroll_ring_buffer_truncates_to_max_duration():
    buf = PreRollRingBuffer(sample_rate=16000, duration_ms=100)  # 1600 samples = 3200 bytes
    assert buf.max_bytes == 3200

    chunk_a = b"\x01\x00" * 1000  # 2000 bytes
    chunk_b = b"\x02\x00" * 1000  # 2000 bytes
    buf.append(chunk_a)
    buf.append(chunk_b)

    snap = buf.snapshot()
    assert len(snap) == 3200
    # Most recent bytes must be chunk_b
    assert snap[-2000:] == chunk_b
    assert snap[:1200] == chunk_a[-1200:]


def test_resample_24k_to_16k_preserves_duration():
    # 0.1s sine wave at 24kHz -> 2400 samples
    t = np.arange(2400, dtype=np.float32) / 24000.0
    sine = (np.sin(2.0 * np.pi * 440.0 * t) * 10000.0).astype(np.int16)
    out = resample_pcm16(sine.tobytes(), src_rate=24000, dst_rate=16000)
    out_samples = np.frombuffer(out, dtype=np.int16)
    # Expected 0.1s at 16kHz = 1600 samples (±2 for resampler filter edge)
    assert abs(out_samples.size - 1600) <= 2


def test_synthesize_chime_non_empty():
    for kind in ("wake", "end", "notify", "error"):
        pcm = synthesize_chime(kind, sample_rate=16000)
        samples = np.frombuffer(pcm, dtype=np.int16)
        assert samples.size > 1000
        assert int(np.max(np.abs(samples))) > 500


def test_korean_keyword_tokenization_syllable_and_sentencepiece(tmp_path: Path):
    # Syllable-level vocab
    syllable_vocab = {"헤", "이", "버", "니"}
    assert format_korean_keyword_tokens("헤이 버니", syllable_vocab) == "헤 이 버 니"

    # SentencePiece vocab
    sp_vocab = {"▁헤이", "▁버니", "▁맥스"}
    assert format_korean_keyword_tokens("헤이 버니", sp_vocab) == "▁헤이 ▁버니"

    # Build keywords.txt
    tokens_file = tmp_path / "tokens.txt"
    tokens_file.write_text("헤 1\n이 2\n버 3\n니 4\n", encoding="utf-8")
    out_kw = build_keywords_file(
        [WakeWordKeyword(text="헤이 버니", boost=2.0, threshold=0.35)],
        tokens_path=tokens_file,
        dest_path=tmp_path / "keywords.txt",
    )
    content = out_kw.read_text(encoding="utf-8").strip()
    assert content == "헤 이 버 니 :2.00 #0.35 @헤이_버니"


def test_korean_jamo_fuzzy_wakeword_matching():
    assert decompose_hangul_jamo("헤이 버니") == "ㅎㅔㅇㅣㅂㅓㄴㅣ"
    kws = [WakeWordKeyword(text="헤이 버니", aliases=["헤이버니", "에이버니", "헤이보니", "hey bunny"])]

    # Exact match
    kw, score = match_korean_wakeword("헤이 버니 오늘 날씨 어때", kws, threshold=0.72)
    assert kw == "헤이 버니" and score == 1.0

    # Multilingual SenseVoice English output match
    kw_en, score_en = match_korean_wakeword("Hey Bunny!", kws, threshold=0.72)
    assert kw_en == "헤이 버니" and score_en == 1.0

    # Real ASR phonetic variant observed on Pi 5 ("에이 반이")
    kw2, score2 = match_korean_wakeword("에이 반이", kws, threshold=0.72)
    assert kw2 == "헤이 버니" and score2 >= 0.72

    # Unrelated Korean sentence must NOT trigger
    kw3, score3 = match_korean_wakeword("오늘 저녁 뭐 먹을까", kws, threshold=0.72)
    assert kw3 is None and score3 < 0.50


def test_player_prebuffer_and_finish_turn():
    cfg = AudioConfig(
        hardware_output_rate=16000,
        output_sample_rate=16000,
        prebuffer_ms=100,
        lead_in_ms=0,
        keepalive_enabled=False,
    )
    player = FlushableAudioPlayer(cfg)
    # Enqueue 50ms (< 100ms prebuffer) -> should hold silence until primed or finish_turn()
    chunk_50ms = b"\x11\x00" * 800  # 1600 bytes
    player.enqueue_pcm(chunk_50ms, sample_rate=16000)
    assert player._pop_mono_bytes(640) == b"\x00" * 640

    # Enqueue another 60ms -> total 110ms >= 100ms -> now primed and plays audio!
    chunk_60ms = b"\x22\x00" * 960
    player.enqueue_pcm(chunk_60ms, sample_rate=16000)
    out = player._pop_mono_bytes(640)
    assert out == b"\x11\x00" * 320

    # Short utterance < prebuffer still drains once finish_turn() is called
    player.flush()
    player.enqueue_pcm(b"\x33\x00" * 200, sample_rate=16000)
    player.finish_turn()
    out2 = player._pop_mono_bytes(400)
    assert out2 == b"\x33\x00" * 200


def test_player_lead_in_and_keepalive():
    cfg = AudioConfig(
        hardware_output_rate=16000,
        output_sample_rate=16000,
        prebuffer_ms=0,
        lead_in_ms=50,
        keepalive_enabled=True,
        keepalive_freq_hz=60.0,
        keepalive_amp=1200,
    )
    player = FlushableAudioPlayer(cfg)
    # Idle frame is non-zero keepalive wave (<= 1200 LSB)
    idle = np.frombuffer(player._pop_mono_bytes(640), dtype=np.int16)
    assert 0 < int(np.max(np.abs(idle))) <= 1200

    # First speech chunk is preceded by 50ms lead-in (1600 bytes)
    payload = b"\x7f\x10" * 200  # 400 bytes
    player.enqueue_pcm(payload, sample_rate=16000)
    player.finish_turn()
    drained = player._pop_mono_bytes(2000)
    assert drained[1600:] == payload


def test_capture_active_channel_switch_and_sense_voice_normalization():
    from ai_speaker.audio.capture import AudioCapture
    from ai_speaker.wakeword.sherpa_kws import SherpaKoreanWakeWord

    cap = AudioCapture(AudioConfig(input_channels=2, input_channel=1))
    assert cap._active_channel == 1
    assert cap._input_gain == 1.0
    cap.set_active_channel(0, gain=3.0)
    assert cap._active_channel == 0
    assert cap._input_gain == 3.0
    cap.set_active_channel(1, gain=1.0)
    assert cap._active_channel == 1
    assert cap._input_gain == 1.0

    # Quiet post-AEC speech (peak 0.1) boosted toward 0.65 without clipping
    quiet = np.array([0.0, 0.1, -0.05], dtype=np.float32)
    norm = SherpaKoreanWakeWord._normalize_for_sense_voice(quiet)
    assert np.isclose(float(np.max(np.abs(norm))), 0.65, atol=0.01)

    # Pure near-silence (peak 0.001) must NOT be amplified
    silence = np.array([0.001, -0.001], dtype=np.float32)
    norm_s = SherpaKoreanWakeWord._normalize_for_sense_voice(silence)
    assert np.allclose(norm_s, silence)


