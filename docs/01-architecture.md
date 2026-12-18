# Raspberry Pi 5 AI 스피커 기본 설계 및 연동 구조

> **[핵심 요약]** Raspberry Pi 5와 reSpeaker XVF3800 4-Mic Array를 조합해 만든 한국어 AI 스피커(`버니`)의 핵심 아키텍처입니다. 호출어(`헤이 버니`)는 로컬에서 오프라인으로 감지해 비용과 지연을 없애고, 감지 순간에만 Gemini Live API 양방향 음성 세션을 열어 응답합니다. 모든 외부 기능은 `ToolRegistry` 기반 애드온으로 분리해 새 기능을 독립적으로 붙일 수 있게 설계했습니다.

---

## 1. 아키텍처 배경 및 구성 (Context & Overview)

AI 스피커는 크게 **귀(마이크)**, **두뇌(AI)**, **입(스피커)**, **손발(도구 애드온)** 네 가지로 나뉩니다.

- **하드웨어**: Raspberry Pi 5 + Seeed Studio **reSpeaker XVF3800** (4-Mic 어레이 + 하드웨어 에코 제거 AEC + 12개 RGB LED)
- **오디오 서버**: **PipeWire** — AI 음성, 마이크 녹음, 음악 재생이 하나의 USB 오디오 장치를 충돌 없이 공유합니다.
- **로컬 호출어 감지**: `Silero VAD` + `sherpa-onnx (SenseVoice-Small)` — 100% 오프라인 동작 (무료·키 만료 없음)
- **실시간 음성 AI**: **Gemini Live API** (`gemini-4-live`) — STT → LLM → TTS 단계를 나누지 않고 음성을 직접 주고받아 응답 지연을 줄였습니다.

```mermaid
flowchart LR
    User["사용자 음성"] --> Mic["XVF3800 마이크\n(HW AEC 16kHz)"]
    Mic --> PW["PipeWire\n(pw-cat)"]
    PW --> WW["로컬 호출어 감지\n(Silero VAD + sherpa-onnx)"]
    WW -->|"헤이 버니 감지"| Orch["Orchestrator\n(상태 머신 / Audio Focus)"]
    Orch <-->|"양방향 PCM 음성"| Gemini["Gemini Live API"]
    Orch -->|"24kHz -> 16kHz"| Spk["XVF3800 스피커 출력"]
    Orch <--> Reg["ToolRegistry\n(애드온 도구 계층)"]
    Reg --> A1["로컬 도구\n(볼륨·타이머·MP3)"]
    Reg --> A2["Spotify Soloist\n(음악 재생)"]
    Reg --> A3["Hue / KakaoTalk MCP\n(스마트홈·메신저)"]
```

---

## 2. 대안 검토 및 선택 이유 (Design Decisions & Trade-offs)

| 영역 | 기존 일반 방식 | 채택한 방식 | 채택 이유 |
|---|---|---|---|
| **호출어 감지** | 상용 SDK (Porcupine 등) | `sherpa-onnx` + 자모 유사도 매칭 | 100% 오프라인 오픈소스, 키 만료 없음, `config.yaml`에서 호출어 자유 변경 |
| **음성 대화** | STT → LLM → TTS 직렬 연결 | **Gemini Live API** (End-to-End) | 음성을 직접 스트리밍해 응답 속도가 빠르고 억양이 자연스러움 |
| **오디오 제어** | ALSA 직접 점유 (`hw:2,0`) | **PipeWire** (`pw-cat` / `systemd --user`) | AI 음성 + 음악 플레이어(Spotify 등)가 스피커를 동시에 충돌 없이 공유 |
| **기능 확장** | 오케스트레이터에 직접 하드코딩 | **`ToolRegistry` 애드온 구조** | 도구 등록만 추가하면 Gemini가 음성을 이해해 자동으로 함수를 호출 |

---

## 3. 핵심 동작 흐름 (Core Flow)

스피커는 `IDLE → LISTENING → THINKING → SPEAKING` 4단계 상태 머신으로 동작하며, XVF3800의 12개 RGB LED가 현재 상태를 바로 보여줍니다.

1. **대기 (`IDLE`)**: 마이크 음성을 로컬 `Silero VAD`로 감시합니다. 목소리가 들릴 때만 `sherpa-onnx`가 호출어(`헤이 버니` / `안녕 버니`)인지 판별합니다.
2. **세션 시작 (`LISTENING`)**: 호출어가 감지되면 차임벨을 울리고, 재생 중인 음악이 있으면 **Audio Focus**로 자동 일시정지합니다. 직전 300ms 프리롤 버퍼와 함께 Gemini Live 세션을 엽니다.
3. **도구 실행 (`THINKING`)**: 사용자가 *"불 켜줘"*, *"아이유 노래 틀어줘"*처럼 요청하면 Gemini가 `ToolRegistry`에 등록된 도구를 호출합니다.
4. **응답 및 복귀 (`SPEAKING → IDLE`)**: 24kHz 음성을 16kHz로 리샘플링해 스피커로 출력합니다. 대화가 끝나거나 무음이 이어지면 세션을 닫고, 일시정지했던 음악을 자동으로 이어서 재생합니다.

> **안전 가드레일**: 카카오톡 메시지 발송(`kakaotalk_send_message`)처럼 외부로 전파되는 도구는 `require_confirmation` 옵션을 통해 AI가 먼저 내용을 복창하고, 사용자가 명시적으로 확인한 뒤에만 실행합니다.

---

## 4. 애드온 확장 구조 (How Add-ons Plug In)

앞으로 새로운 기능(음악, 날씨, 스마트홈, 일정 등)을 추가할 때 핵심 음성 파이프라인은 건드리지 않습니다. 아래 3단계만 추가하면 됩니다.

1. **도구 모듈 작성 (`src/ai_speaker/tools/<addon>.py`)**: 실제 동작 함수와 `register_<addon>_tools(registry, config)` 함수를 정의합니다.
2. **설정 연결 (`config.py`, `config.yaml`, `.env`)**: 기능 On/Off와 주소는 `config.yaml`에, API 키·토큰 같은 민감 정보는 `.env`에 분리합니다.
3. **오케스트레이터 등록 (`core/orchestrator.py`)**: `startup()`에서 `register_*_tools()`를 호출합니다.

### 애드온 문서 목록
- [애드온 #1: Spotify (Soloist + Web API) 음악 재생 연동](./addons/spotify-soloist.md)
