"""Korean custom Wake Word engine using sherpa-onnx (Streaming ASR + Jamo fuzzy matching or KWS)."""

from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path

import numpy as np

from ai_speaker.config import WakeWordConfig, WakeWordKeyword
from ai_speaker.wakeword.base import WakeWordEngine, WakeWordMatch
from ai_speaker.wakeword.vad import VoiceActivityGate

logger = logging.getLogger(__name__)

# Hangul Unicode decomposition tables
_CHOSEONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_JUNGSEONG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_JONGSEONG = ("",) + tuple("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")


def decompose_hangul_jamo(text: str) -> str:
    """Decompose Korean Hangul syllables into Jamo characters (whitespace removed)."""
    out: list[str] = []
    for ch in text.strip().lower():
        if ch.isspace():
            continue
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            cho = idx // 588
            jung = (idx % 588) // 28
            jong = idx % 28
            out.append(_CHOSEONG[cho])
            out.append(_JUNGSEONG[jung])
            if jong:
                out.append(_JONGSEONG[jong])
        elif ch.isalnum():
            out.append(ch)
    return "".join(out)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def jamo_substring_similarity(haystack: str, needle: str) -> float:
    """Compute best normalized Jamo similarity (0.0..1.0) of `needle` inside `haystack`."""
    h = decompose_hangul_jamo(haystack)
    n = decompose_hangul_jamo(needle)
    if not h or not n:
        return 0.0
    if n in h:
        return 1.0
    if len(h) < max(2, int(len(n) * 0.6)):
        return 0.0

    best = 0.0
    n_len = len(n)
    min_w = max(1, n_len - 2)
    max_w = min(len(h), n_len + 2)
    for win_len in range(min_w, max_w + 1):
        for start in range(0, len(h) - win_len + 1):
            sub = h[start : start + win_len]
            dist = _levenshtein(sub, n)
            score = 1.0 - (dist / max(len(sub), n_len))
            if score > best:
                best = score
                if best >= 0.99:
                    return best
    return best


def match_korean_wakeword(
    transcript: str,
    keywords: list[WakeWordKeyword],
    threshold: float = 0.72,
) -> tuple[str | None, float]:
    """Check if `transcript` matches any configured Korean wake word (exact or Jamo fuzzy)."""
    if not transcript or not transcript.strip():
        return None, 0.0

    best_kw: str | None = None
    best_score = 0.0

    for kw in keywords:
        candidates = [kw.text, *kw.aliases]
        for cand in candidates:
            score = jamo_substring_similarity(transcript, cand)
            if score > best_score:
                best_score = score
                best_kw = kw.text

    if best_kw is not None and best_score >= threshold:
        return best_kw, best_score
    return None, best_score


def _find_onnx(model_dir: Path, prefix: str) -> Path:
    """Locate `<prefix>*.int8.onnx` first, falling back to `<prefix>*.onnx`."""
    int8_matches = sorted(model_dir.glob(f"{prefix}*.int8.onnx"))
    if int8_matches:
        return int8_matches[0]
    matches = sorted(model_dir.glob(f"{prefix}*.onnx"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find {prefix}*.onnx in {model_dir}")


def _load_token_set(tokens_path: Path) -> set[str]:
    tokens: set[str] = set()
    with tokens_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if parts:
                tokens.add(parts[0])
    return tokens


def format_korean_keyword_tokens(text: str, valid_tokens: set[str]) -> str:
    """Convert Korean wake word text into space-separated tokens matching tokens.txt."""
    cleaned = text.strip()
    if not cleaned:
        return ""

    sp_prefix = "\u2581"
    if any(t.startswith(sp_prefix) for t in valid_tokens):
        out: list[str] = []
        for word in cleaned.split():
            target = sp_prefix + word
            i = 0
            while i < len(target):
                matched = None
                for j in range(len(target), i, -1):
                    cand = target[i:j]
                    if cand in valid_tokens:
                        matched = cand
                        i = j
                        break
                if matched is not None:
                    out.append(matched)
                else:
                    ch = target[i]
                    if ch in valid_tokens:
                        out.append(ch)
                    i += 1
        if out:
            return " ".join(out)

    chars = [ch for ch in cleaned if not ch.isspace()]
    matched_chars = [ch for ch in chars if (not valid_tokens or ch in valid_tokens)]
    return " ".join(matched_chars if matched_chars else chars)


def build_keywords_file(
    keywords: list[WakeWordKeyword],
    tokens_path: Path,
    dest_path: Path,
) -> Path:
    """Generate sherpa-onnx keywords.txt from WakeWordConfig entries."""
    valid_tokens = _load_token_set(tokens_path) if tokens_path.is_file() else set()
    lines: list[str] = []
    for kw in keywords:
        tok_seq = kw.tokens.strip() or format_korean_keyword_tokens(kw.text, valid_tokens)
        if not tok_seq:
            continue
        safe_label = "_".join(kw.text.strip().split())
        lines.append(f"{tok_seq} :{kw.boost:.2f} #{kw.threshold:.2f} @{safe_label}")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Generated keywords.txt (%d keyword(s)) at %s", len(lines), dest_path)
    return dest_path


class SherpaKoreanWakeWord(WakeWordEngine):
    """Two-stage local Korean custom Wake Word detector.

    Stage 1: Silero VAD with a 500ms pre-speech ring buffer so onset syllables are never clipped.
    Stage 2:
      - `sense_voice` (default): sherpa-onnx SenseVoice-Small (multilingual ko+en int8) + Jamo/text fuzzy match.
      - `asr_fuzzy`: sherpa-onnx streaming Korean OnlineRecognizer + Hangul Jamo fuzzy match.
      - `kws`: sherpa-onnx KeywordSpotter with keywords.txt.
    """

    def __init__(
        self,
        config: WakeWordConfig,
        model_dir: Path,
        vad_model_path: Path | None = None,
        sample_rate: int = 16000,
    ) -> None:
        self.config = config
        self.model_dir = model_dir
        self.vad_model_path = vad_model_path
        self.sample_rate = sample_rate
        self._offline_recognizer = None
        self._recognizer = None
        self._kws = None
        self._stream = None
        self._vad: VoiceActivityGate | None = None

        # Pre-speech float32 ring buffer to preserve onset syllables before VAD flips True
        self._pre_speech_max = int(sample_rate * (config.pre_speech_ms / 1000.0))
        self._pre_speech_chunks: deque[np.ndarray] = deque()
        self._pre_speech_samples = 0

        # Rolling utterance buffer for SenseVoice offline recognition (max 3.0s)
        self._utt_max_samples = int(sample_rate * 3.0)
        self._utt_chunks: deque[np.ndarray] = deque()
        self._utt_samples = 0
        self._utt_total_fed = 0
        self._last_sv_eval_fed = 0

        self._in_speech = False
        self._silence_samples = 0
        self._cooldown_until = 0.0
        self._last_text = ""
        self._music_playing = False

    def set_music_playing(self, playing: bool) -> None:
        """Inform detector whether background music is active (enables tighter music-tail matching)."""
        flag = bool(playing)
        if flag != self._music_playing:
            self._music_playing = flag
            logger.debug("WakeWord music_playing mode -> %s", flag)

    def initialize(self) -> None:
        import sherpa_onnx  # type: ignore

        tokens_path = self.model_dir / "tokens.txt"
        if not tokens_path.is_file():
            raise FileNotFoundError(
                f"Wake word model not found in {self.model_dir}. "
                "Run: python3 ops/download_models.py"
            )

        if self.config.mode == "sense_voice":
            model_path = _find_onnx(self.model_dir, "model")
            self._offline_recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_path),
                tokens=str(tokens_path),
                num_threads=self.config.num_threads,
                sample_rate=self.sample_rate,
                language=self.config.language,
                use_itn=False,
                provider="cpu",
            )
            loaded_model_name = model_path.name
        elif self.config.mode == "kws":
            encoder = _find_onnx(self.model_dir, "encoder")
            decoder = _find_onnx(self.model_dir, "decoder")
            joiner = _find_onnx(self.model_dir, "joiner")
            keywords_file = build_keywords_file(
                self.config.keywords,
                tokens_path=tokens_path,
                dest_path=self.model_dir / "keywords.generated.txt",
            )
            self._kws = sherpa_onnx.KeywordSpotter(
                tokens=str(tokens_path),
                encoder=str(encoder),
                decoder=str(decoder),
                joiner=str(joiner),
                num_threads=self.config.num_threads,
                keywords_file=str(keywords_file),
                keywords_score=self.config.keywords[0].boost if self.config.keywords else 2.0,
                keywords_threshold=self.config.keywords[0].threshold if self.config.keywords else 0.35,
                provider="cpu",
            )
            self._stream = self._kws.create_stream()
            loaded_model_name = encoder.name
        else:
            encoder = _find_onnx(self.model_dir, "encoder")
            decoder = _find_onnx(self.model_dir, "decoder")
            joiner = _find_onnx(self.model_dir, "joiner")
            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(tokens_path),
                encoder=str(encoder),
                decoder=str(decoder),
                joiner=str(joiner),
                num_threads=self.config.num_threads,
                sample_rate=self.sample_rate,
                feature_dim=80,
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=1.2,
                rule2_min_trailing_silence=0.7,
                rule3_min_utterance_length=8.0,
                provider="cpu",
            )
            self._stream = self._recognizer.create_stream()
            loaded_model_name = encoder.name

        if self.config.vad_enabled:
            self._vad = VoiceActivityGate(
                model_path=self.vad_model_path,
                sample_rate=self.sample_rate,
                threshold=self.config.vad_threshold,
            )
            self._vad.initialize()

        logger.info(
            "SherpaKoreanWakeWord initialized (mode=%s, model=%s, keywords=%s, sim_thresh=%.2f)",
            self.config.mode,
            loaded_model_name,
            [k.text for k in self.config.keywords],
            self.config.similarity_threshold,
        )

    def _push_pre_speech(self, samples: np.ndarray) -> None:
        self._pre_speech_chunks.append(samples)
        self._pre_speech_samples += samples.size
        while self._pre_speech_samples > self._pre_speech_max and self._pre_speech_chunks:
            dropped = self._pre_speech_chunks.popleft()
            self._pre_speech_samples -= dropped.size

    def _drain_pre_speech(self) -> np.ndarray | None:
        if not self._pre_speech_chunks:
            return None
        combined = np.concatenate(list(self._pre_speech_chunks))
        self._pre_speech_chunks.clear()
        self._pre_speech_samples = 0
        return combined

    def _push_utterance(self, samples: np.ndarray) -> None:
        self._utt_chunks.append(samples)
        self._utt_samples += samples.size
        self._utt_total_fed += samples.size
        while self._utt_samples > self._utt_max_samples and self._utt_chunks:
            dropped = self._utt_chunks.popleft()
            self._utt_samples -= dropped.size

    def _clear_utterance(self) -> None:
        self._utt_chunks.clear()
        self._utt_samples = 0
        self._utt_total_fed = 0
        self._last_sv_eval_fed = 0

    @staticmethod
    def _normalize_for_sense_voice(audio: np.ndarray) -> np.ndarray:
        """Apply safe peak normalization so quiet post-AEC double-talk is clear for SenseVoice."""
        if audio.size == 0:
            return audio
        peak = float(np.max(np.abs(audio)))
        if peak < 0.008 or peak >= 0.65:
            return audio
        gain = min(8.0, 0.65 / peak)
        return np.clip(audio * gain, -1.0, 1.0).astype(np.float32, copy=False)

    def _decode_sense_voice_chunk(self, audio: np.ndarray) -> str:
        assert self._offline_recognizer is not None
        norm = self._normalize_for_sense_voice(audio)
        stream = self._offline_recognizer.create_stream()
        stream.accept_waveform(self.sample_rate, norm)
        self._offline_recognizer.decode_stream(stream)
        return getattr(stream.result, "text", "").strip()

    def _eval_sense_voice(self, now: float, log_no_match: bool) -> WakeWordMatch | None:
        if self._offline_recognizer is None or self._utt_samples < int(self.sample_rate * 0.35):
            return None
        audio = np.concatenate(list(self._utt_chunks))
        threshold = (
            max(0.62, self.config.similarity_threshold - 0.08)
            if self._music_playing
            else self.config.similarity_threshold
        )

        text = self._decode_sense_voice_chunk(audio)
        self._last_sv_eval_fed = self._utt_total_fed

        matched_kw: str | None = None
        score = 0.0
        if text:
            matched_kw, score = match_korean_wakeword(
                text, self.config.keywords, threshold=threshold
            )

        # If music/VAD kept buffer long (>1.6s), also decode the latest 1.4s tail cleanly
        tail_samples = int(self.sample_rate * 1.4)
        if matched_kw is None and audio.size > int(self.sample_rate * 1.6):
            tail_text = self._decode_sense_voice_chunk(audio[-tail_samples:])
            if tail_text and tail_text != text:
                t_kw, t_score = match_korean_wakeword(
                    tail_text, self.config.keywords, threshold=threshold
                )
                if t_kw is not None or t_score > score:
                    matched_kw, score, text = t_kw, t_score, tail_text

        if not text:
            return None

        if matched_kw is not None:
            logger.info(
                "[wake word 감지] keyword='%s' (mode=sense_voice, heard='%s', score=%.2f, music=%s)",
                matched_kw,
                text,
                score,
                self._music_playing,
            )
            self._clear_utterance()
            self._in_speech = False
            self._silence_samples = 0
            self._cooldown_until = now + self.config.cooldown_sec
            return WakeWordMatch(keyword=matched_kw, raw_result=text)

        if log_no_match:
            logger.info("WakeWord heard (sense_voice, no match, score=%.2f): '%s'", score, text)
        return None

    def process_pcm16(self, pcm_bytes: bytes) -> WakeWordMatch | None:
        if (self._stream is None and self._offline_recognizer is None) or not pcm_bytes:
            return None

        now = time.monotonic()
        if now < self._cooldown_until:
            return None

        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        hangover_samples = int(self.sample_rate * (0.45 if self._offline_recognizer is not None else 0.8))

        # Stage 1: VAD gate with sample-accurate pre-speech ring buffer & hangover
        if self._vad is not None:
            speech_now = self._vad.is_speech(samples)
            if speech_now:
                self._silence_samples = 0
                if not self._in_speech:
                    self._in_speech = True
                    pre = self._drain_pre_speech()
                    if pre is not None and pre.size > 0:
                        if self._offline_recognizer is not None:
                            self._push_utterance(pre)
                        else:
                            self._stream.accept_waveform(self.sample_rate, pre)
            else:
                if not self._in_speech:
                    self._push_pre_speech(samples)
                    return None
                self._silence_samples += samples.size
                if self._silence_samples >= hangover_samples:
                    self._in_speech = False
                    self._silence_samples = 0
                    if self._offline_recognizer is not None:
                        match = self._eval_sense_voice(now, log_no_match=True)
                        self._clear_utterance()
                        if match is not None:
                            return match
                    else:
                        match = self._finalize_segment()
                        if match is not None:
                            return match
                    self._push_pre_speech(samples)
                    return None

        # Stage 2: SenseVoice offline sliding evaluation OR streaming transducer decode
        if self._offline_recognizer is not None:
            self._push_utterance(samples)
            # Mid-utterance check (triggers even if user keeps speaking right after wake word)
            if (
                self._utt_samples >= int(self.sample_rate * 0.75)
                and (self._utt_total_fed - self._last_sv_eval_fed) >= int(self.sample_rate * 0.32)
            ):
                return self._eval_sense_voice(now, log_no_match=False)
            return None

        self._stream.accept_waveform(self.sample_rate, samples)
        return self._decode_current(now)

    def _decode_current(self, now: float) -> WakeWordMatch | None:
        if self._kws is not None:
            while self._kws.is_ready(self._stream):
                self._kws.decode_stream(self._stream)
                result = self._kws.get_result(self._stream)
                keyword = result.strip() if isinstance(result, str) else getattr(result, "keyword", "").strip()
                if keyword:
                    self._reset_stream_only()
                    self._cooldown_until = now + self.config.cooldown_sec
                    logger.info("[wake word 감지] keyword='%s' (mode=kws, raw='%s')", keyword, result)
                    return WakeWordMatch(keyword=keyword, raw_result=str(result))
            return None

        assert self._recognizer is not None
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)

        raw = self._recognizer.get_result(self._stream)
        text = raw.strip() if isinstance(raw, str) else getattr(raw, "text", "").strip()
        if text and text != self._last_text:
            self._last_text = text
            matched_kw, score = match_korean_wakeword(
                text, self.config.keywords, threshold=self.config.similarity_threshold
            )
            if matched_kw is not None:
                logger.info(
                    "[wake word 감지] keyword='%s' (mode=asr_fuzzy, heard='%s', score=%.2f)",
                    matched_kw,
                    text,
                    score,
                )
                self._reset_stream_only()
                self._in_speech = False
                self._cooldown_until = now + self.config.cooldown_sec
                return WakeWordMatch(keyword=matched_kw, raw_result=text)

        if self._recognizer.is_endpoint(self._stream):
            if self._last_text:
                _, score = match_korean_wakeword(
                    self._last_text, self.config.keywords, threshold=self.config.similarity_threshold
                )
                logger.info("WakeWord heard (no match, score=%.2f): '%s'", score, self._last_text)
            self._reset_stream_only()
        return None

    def _finalize_segment(self) -> WakeWordMatch | None:
        """Flush short tail silence at end of a VAD speech segment and check final match."""
        tail = np.zeros(int(self.sample_rate * 0.3), dtype=np.float32)
        self._stream.accept_waveform(self.sample_rate, tail)
        match = self._decode_current(time.monotonic())
        if match is not None:
            return match
        if self._last_text:
            _, score = match_korean_wakeword(
                self._last_text, self.config.keywords, threshold=self.config.similarity_threshold
            )
            logger.info("WakeWord heard (no match, score=%.2f): '%s'", score, self._last_text)
        self._reset_stream_only()
        return None

    def _reset_stream_only(self) -> None:
        self._last_text = ""
        if self._kws is not None and self._stream is not None:
            self._kws.reset_stream(self._stream)
        elif self._recognizer is not None and self._stream is not None:
            self._recognizer.reset(self._stream)

    def reset(self) -> None:
        self._in_speech = False
        self._silence_samples = 0
        self._pre_speech_chunks.clear()
        self._pre_speech_samples = 0
        self._clear_utterance()
        if self._vad is not None:
            self._vad.reset()
        try:
            self._reset_stream_only()
        except Exception:
            if self._kws is not None:
                self._stream = self._kws.create_stream()
            elif self._recognizer is not None:
                self._stream = self._recognizer.create_stream()
