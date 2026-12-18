# Raspberry Pi 5 + XVF3800 AI 스피커 설계안

- **작성일**: 2026-12-12
- **버전**: v0.2 (Philips Hue 스마트 조명 제어 및 Pi 5 리소스·온도 모니터링 반영)
- **대상 환경**: Raspberry Pi 5 (`Maxbunny`, Debian 13 trixie aarch64) 직접 구축
- **핵심 구성**: reSpeaker XVF3800 4-Mic Array + 직결 스피커 + Gemini Live API (`gemini-4-live`) + 로컬 한국어 커스텀 Wake Word + KakaoTalk MCP / Rakazo / Philips Hue 연동

---

## 1. 목표 및 핵심 요구사항

1. **자연스러운 한국어 음성 대화**: 초저지연 양방향 스트리밍 및 말 끊기(Barge-in) 지원
2. **한국어 커스텀 호출어(Wake Word)**: 100% 라즈베리파이 로컬(오프라인) 처리, API 비용 및 상용 라이선스 만료 리스크 배제
3. **기존 구축 서비스 및 스마트홈 연동**:
   - 라즈베리파이 5에 상시 가동 중인 **KakaoTalk MCP (`agent-messenger-mcp`)** 직접 연동
   - **Rakazo** 자율 에이전트 플랫폼 비동기 위임 연동
   - **Philips Hue** 로컬 브리지 REST API 연동 (조명 On/Off · 밝기 · 색상 제어, 기존 `AiSpeaker4` 자산 계승)
4. **라즈베리파이 5 직접 구축 및 상시 운영**: `/home/khlim/AI/ai-speaker` 경로, `systemd --user` 기반 자동 기동·복구 및 리소스·온도 헬스체크(`monitor.py`)

---

## 2. 현행 하드웨어 및 서비스 환경 (실측 기준)

2026-12-12 기준 `rpi5` (`192.168.0.x` / Tailscale `100.123.212.x`) 실측 결과입니다.

### 2.1 하드웨어 / 오디오
| 항목 | 실측 스펙 / 상태 | 설계 반영 포인트 |
|---|---|---|
| **호스트** | Raspberry Pi 5 (8GB RAM, BCM2712 aarch64, Linux 6.18.50) | 로컬 KWS/VAD + Python asyncio 데몬 구동에 충분한 여유 |
| **마이크 어레이** | `Seeed Studio reSpeaker XVF3800 4-Mic Array` (`USB 2886:001a`, `bcdDevice 2.06`, USB 2.0 480M, MaxPower 400mA) | 4-Mic Beamforming, NS, HW AEC, DOA, 12x RGB LED, HID 버튼 |
| **스피커 연결** | XVF3800 오디오 출력 단자에 직결 | 모든 출력을 XVF3800으로 라우팅하여 **하드웨어 AEC 레퍼런스** 확보 |
| **ALSA / PipeWire** | `card 2 (Array)`, `hw:2,0` / PipeWire `Sink #77`, `Source #78` (기본 입출력) | 포맷 `S16_LE / 16000Hz / 2ch (FL, FR)` — 재부팅 대비 **장치명 기반 바인딩** 적용 |
| **USB 제어 권한** | `/dev/bus/usb/001/002` 현재 `root:root (664)`, `xvf_host` 미설치 | Phase 0에서 `2886:001a` udev 규칙 추가 및 `pyusb`/`xvf_host` 연동 |
| **기타 연결 장치** | `card 3`: Jieli Technology USB Composite Device (`4c4a:4155`) | XVF3800이 기본 Sink/Source에서 밀리지 않도록 명시적 장치 매칭 필수 |
| **전원 상태** | `vcgencmd get_throttled = 0x50000` (현재 정상, 12/9 과거 저전압 이력) | 상시 운영 시 정격 5V/5A 어댑터 유지 권장 |

### 2.2 기존 소프트웨어 서비스
| 서비스 | 현재 상태 | 엔드포인트 / 기능 |
|---|---|---|
| **KakaoTalk MCP** (`agent-messenger-mcp.service`) | **상시 실행 중** (`bun`, `systemd` enabled) | `http://127.0.0.1:8765/mcp` (Streamable HTTP, 레거시 `/sse` 지원)<br>도구 5종: `kakaotalk_status`, `kakaotalk_whoami`, `kakaotalk_list_chats`, `kakaotalk_get_messages`, `kakaotalk_send_message` |
| **Rakazo** | 현재 Pi 5에서 Docker 컨테이너 미실행 (`~/rakazo` 없음) | 로컬(`127.0.0.1:3100`) 또는 원격 호스트(예: `m8`/Tailscale) 어디든 연결 가능하도록 URL 설정 추상화 및 Graceful Degradation 적용 |

---

## 3. 전체 시스템 아키텍처

### 3.1 2계층 Fast / Heavy 하이브리드 설계
과거 Rakazo 운영 트러블슈팅에서 확인된 바와 같이, 수십 개의 도구 스키마를 단일 LLM 턴에 주입하면 토큰 폭증과 응답 지연이 발생합니다. 이를 방지하기 위해 **즉답 계층(Fast Path)**과 **복합 에이전트 계층(Heavy Path)**을 분리합니다.

```mermaid
flowchart TB
    User["사용자 음성 (한국어)"] --> Mic["reSpeaker XVF3800<br/>4-Mic Beamforming + NS + HW AEC<br/>16kHz PCM In/Out + LED/DOA"]
    Mic -- "16kHz Mono PCM<br/>(PipeWire)" --> PreRoll["Pre-roll Ring Buffer (1.5s)"]
    PreRoll --> Gate["1차 게이트: Silero VAD<br/>(무음 구간 KWS 스킵)"]
    Gate -- "음성 감지 시" --> KWS["2차 감지: sherpa-onnx KWS<br/>(한국어 커스텀 호출어)"]

    KWS -- "호출어 감지" --> Orch["Orchestrator (Python asyncio)<br/>상태 머신 / 타이머 / Audio Focus"]
    Orch <--> HW["XVF3800 Controller (pyusb)<br/>LED 패턴 / DOA 각도 / Mute 버튼"]

    PreRoll -- "세션 활성 시<br/>16kHz PCM 스트림" --> Live["Gemini Live API<br/>(gemini-4-live, WSS)<br/>서버 자동 VAD + Barge-in"]
    Orch <--> Live

    Live -- "24kHz PCM 청크" --> OutQ["Flushable Output Queue<br/>(24kHz -> 16kHz, 40ms 단위)"]
    OutQ -- "16kHz Stereo PCM<br/>(PipeWire -> HW AEC Ref)" --> Mic

    Live -- "Fast Path 도구 호출" --> LocalTools["로컬 제어 도구<br/>볼륨(wpctl) / 미디어 / 타이머 / Philips Hue / 종료"]
    Live -- "Fast Path MCP 호출" --> MCPClient["MCP Client (Streamable HTTP)"]
    MCPClient --> KakaoMCP["KakaoTalk MCP<br/>127.0.0.1:8765/mcp<br/>(발송 시 2단계 확인 필수)"]

    Live -- "Heavy Path 비동기 위임" --> RakazoBridge["Rakazo Bridge<br/>delegate_to_rakazo / status"]
    RakazoBridge -- "HTTP 비동기 작업" --> Rakazo["Rakazo API<br/>(브라우저/가상PC/복합 에이전트)"]
    Rakazo -. "완료 알림 -> IDLE 시 브리핑" .-> Orch
```

---

## 4. 핵심 서브시스템 상세 설계

### 4.1 한국어 커스텀 Wake Word (100% 로컬 오픈소스)

#### 엔진 선정 근거
| 엔진 | 방식 / 라이선스 | 한국어 커스텀 | 평가 및 결정 |
|---|---|---|---|
| **`sherpa-onnx` KWS** | 로컬 오픈소스 (Apache 2.0) | `keywords.txt`에 한국어 텍스트 입력만으로 즉시 적용 (**재학습 불필요**) | **1차 채택** — 무료, 만료 없음, 호출어 즉시 변경 가능 |
| `openWakeWord` | 로컬 오픈소스 (Apache 2.0) | 한국어 합성 음성 대량 생성 + 전용 `.onnx` 모델 학습 필요 | **2차 옵션** — 호출어 확정 후 극저CPU(<3%) 필요 시 교체 가능하도록 인터페이스 추상화 |
| `Picovoice Porcupine` | 클로즈드 상용 SDK (`AccessKey` 필수) | 웹 콘솔에서 `.ppn` 생성 가능 | **비채택** — 성능은 우수하나 영구 무료 티어 종료 및 평가판/모델 만료 정책으로 장기 운영 리스크 존재 |

#### 동작 파이프라인
1. **상시 16kHz 오디오 수집**: XVF3800에서 20~30ms 청크 수신 (외부 전송 없음)
2. **Pre-roll Ring Buffer (~1.5초)**: 호출어 직후 쉬지 않고 명령을 이어 말해도 앞 음절이 잘리지 않도록 직전 오디오 보관
3. **1차 필터 (`Silero VAD`)**: 무음 구간에서는 KWS 추론을 스킵해 Pi 5 IDLE CPU 점유율을 ~5~10% 이하로 유지
4. **2차 감지 (`sherpa-onnx` 한국어 Zipformer int8)**: `keywords.txt`의 목표 한국어 키워드(`boosting_score`, `trigger_threshold` 튜닝) 매칭 시 세션 트리거

---

### 4.2 발화 종료(End-of-Speech) 및 대화 세션 라이프사이클

"끝나는 지점"을 **한 턴의 끝**과 **전체 세션의 끝** 2단계로 분리합니다.

#### ① 한 턴(명령)의 끝 판별 — Gemini Live 서버 자동 VAD
- `realtime_input_config.automatic_activity_detection` 사용:
  - `silence_duration_ms`: `500~800ms` (말이 멈춘 뒤 침묵 판정 기준)
  - `end_of_speech_sensitivity`: `END_SENSITIVITY_LOW` (한국어 숨 고르기/사고 중 성급한 끊김 방지)
  - `start_of_speech_sensitivity`: `START_SENSITIVITY_HIGH`, `prefix_padding_ms`: `100~200ms`
- **Barge-in 보완**: AI가 먼저 대답을 시작하더라도 사용자가 이어 말하면 XVF3800 HW AEC + Gemini `interrupted=True` 신호로 **출력 큐를 즉시 Flush(< 100ms)**하고 다시 `LISTENING`으로 복귀
- *(백업 옵션)* 극심한 소음 환경에서는 서버 VAD를 끄고(`disabled: true`), 로컬 `Silero VAD`로 `activity_start` / `activity_end`를 수동 제어 가능

#### ② 전체 세션의 끝 판별 — IDLE 복귀 (비용 통제)
1. **연속 대화 무음 타임아웃 (`10~15초`)**: AI 응답 종료 후 추가 발화가 없으면 세션 종료
2. **명시적 종료 도구 (`end_conversation`)**: *"고마워"*, *"이제 됐어"*, *"종료해"* 발화 시 짧은 끝인사 후 즉시 종료
3. **무응답 빠른 종료 (`5~6초`)**: 호출어 오인식 등으로 깨어난 뒤 실제 발화가 없으면 빠르게 종료
4. **세션 상한 (`300초`)**: 의도치 않은 장기 연결로 인한 API 과금 폭주 방지

#### 상태 머신 (State Machine)
```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LISTENING: 한국어 호출어 감지 (차임벨 + Live 연결)
    LISTENING --> IDLE: 무응답 타임아웃 (5~6초) / 무음 타임아웃 (12초)
    LISTENING --> THINKING: 발화 종료 (서버 VAD)
    THINKING --> SPEAKING: 24kHz 오디오 청크 수신
    THINKING --> THINKING: Fast Path Tool / MCP 실행
    SPEAKING --> LISTENING: 응답 완료 (연속 대화 윈도우 진입)
    SPEAKING --> LISTENING: Barge-in (interrupted -> 출력 큐 Flush)
    LISTENING --> IDLE: end_conversation 호출 / 최대 세션 시간 도달
    IDLE --> MUTED: 물리 Mute 버튼
    LISTENING --> MUTED: 물리 Mute 버튼
    MUTED --> IDLE: Mute 해제
```

---

### 4.3 XVF3800 오디오·하드웨어 통합 설계

1. **HW AEC 보장 (출력 단일화)**: AI 음성, 차임벨, 로컬 음악 재생 등 모든 오디오를 반드시 XVF3800(`reSpeaker XVF3800 4-Mic Array`)으로 출력
2. **채널 매핑 검증**: `16kHz S16_LE 2ch (FL, FR)` 중 AEC+Beamforming이 적용된 Mono 채널을 `xvf_host` (`AUDIO_MGR_OP_L/R`)로 확인 후 입력 소스로 고정
3. **오디오 포맷 정합**:
   - **입력**: `16kHz, S16_LE, Mono` → `audio/pcm;rate=16000` (리샘플링 없음)
   - **출력**: Gemini `24kHz, S16_LE, Mono` → `16kHz` 리샘플링(`soxr` 또는 PipeWire) 후 20~40ms 단위 Flushable 큐로 스트리밍
4. **Audio Focus (미디어 공존)**: 로컬 음악(`~/dream.mp3` 등) 재생 중 호출어가 감지되면 자동 일시정지(또는 20% 덕킹) → 대화 종료 후 복원
5. **LED 링 & DOA 피드백 (`pyusb` + udev `2886:001a`)**:
   - `IDLE`: 소등
   - `LISTENING`: 청록색 + **DOA(`AEC_AZIMUTH_VALUES`) 방향 LED 하이라이트**
   - `THINKING / MCP`: 파란색 회전
   - `SPEAKING`: 부드러운 브리딩
   - `MUTED`: 빨간색 고정

---

### 4.4 KakaoTalk MCP, Rakazo 및 Philips Hue 연동 설계

#### A. KakaoTalk MCP 직접 연동 (Fast Path)
- **연결 방식**: Python `mcp` 공식 SDK의 Streamable HTTP 클라이언트로 `http://127.0.0.1:8765/mcp` 접속
- **동적 브리지**: 기동 시 `list_tools()`로 도구 목록을 받아 Gemini Live `FunctionDeclaration`에 등록
- **음성 오발송 방지 가드레일 (2단계 확인 정책)**:
  - 읽기 도구(`status`, `whoami`, `list_chats`, `get_messages`): 즉시 실행 후 음성 요약
  - 쓰기 도구(`kakaotalk_send_message`): 코드 레벨 가드 + 시스템 프롬프트로 **수신자·메시지 내용을 음성 복창하고 사용자의 명시적 확인(*"보내줘"*)을 받은 뒤에만 실행**
- **확장성**: 추후 추가 MCP 서버는 `config.yaml`의 `mcp_servers` 배열에 URL만 추가하면 자동 로드

#### B. Rakazo 비동기 위임 연동 (Heavy Path)
- **노출 도구 (2개만 유지하여 토큰/지연 최소화)**:
  - `delegate_to_rakazo(instruction, bot_name?)`: 브라우저 제어·파일 작업·스케줄 등 복합 작업을 Rakazo API로 비동기 전달 후 `task_id` 즉시 반환
  - `get_rakazo_task_status(task_id)`: 작업 진행률 및 결과 요약 조회
- **비동기 브리핑 UX**:
  - 위임 즉시 *"라카조에게 요청을 넘겼습니다. 완료되면 알려드릴게요."* 안내 후 대화 지속 가능
  - 백그라운드 폴러가 완료 감지 시, 스피커가 `IDLE` 상태일 때 짧은 알림음 후 핵심 결과만 요약 발화
- **Graceful Degradation**: Rakazo 서버가 중지되어 있거나 원격 호스트 연결 실패 시에도 AI 스피커 기본 대화 + KakaoTalk MCP + 로컬 기능은 영향 없이 동작

#### C. Philips Hue 스마트 조명 연동 (Fast Path 로컬 도구)
기존 `ref/AiSpeaker`의 `PhilipsHueService.java`를 계승하되, 프롬프트 문자열 키워드 매칭(`PHILIPS_HUE_ON`) 대신 **Gemini Live 네이티브 Function Calling**으로 고도화합니다.
- **대상 엔드포인트**: 로컬 Hue Bridge REST API (`PUT http://<HUE_HOST>/api/<HUE_USERNAME>/lights/<LIGHT_ID>/state`)
- **노출 도구 (구조화 파라미터)**:
  - `hue_set_power(on: bool, light_id?: int)`: 조명 켜기/끄기
  - `hue_set_brightness(brightness: int, light_id?: int)`: 밝기 조절 (`0~254` 또는 백분율 `0~100%` 자동 매핑)
  - `hue_set_color(hue: int, saturation: int, light_id?: int)`: 색상(`0~65535`) · 채도(`0~254`) 조절 (자연어 색상명 → HSB 변환 지원)
- **보안 및 설정**: `HUE_HOST`(`192.168.0.x` 등)와 `HUE_USERNAME`은 `.env`에 보관하고, `default_light_id`(`3` 등)는 `config.yaml`에서 관리하며 비동기 HTTP(`httpx`)로 호출해 음성 루프 블로킹을 방지합니다.

---

## 5. 라즈베리파이 5 배치 및 디렉토리 구조

- **설치 경로**: `/home/khlim/AI/ai-speaker`
- **실행 환경**: Python 3.11+ 독립 가상환경 (`venv` / `uv`), 단일 `asyncio` 데몬
- **서비스 등록**: `systemd --user` (`ai-speaker.service`) + `loginctl enable-linger khlim`
  - PipeWire(`pipewire-0`)가 `khlim` 유저 세션에서 동작하므로 시스템 서비스가 아닌 `--user` 유닛 사용
- **예상 리소스**: RAM ~300~400MB / IDLE CPU ~5~10% / 대화 시 CPU ~15~20% (Pi 5 8GB 기준 여유 충분)

```text
/home/khlim/AI/ai-speaker/
├── .env                         # GEMINI_API_KEY, RAKAZO_API_TOKEN 등 (chmod 600)
├── config.yaml                  # 모델, 호출어, VAD, MCP/Rakazo 엔드포인트 설정
├── models/                      # sherpa-onnx 한국어 int8 KWS 모델 + Silero VAD 모델
├── src/
│   ├── main.py                  # 엔트리포인트, 시그널 처리, 재연결 루프
│   ├── core/
│   │   ├── orchestrator.py      # 상태 머신, 연속 대화 타이머, Barge-in, Audio Focus
│   │   └── events.py            # 내부 비동기 이벤트 버스
│   ├── audio/
│   │   ├── capture.py           # XVF3800 16kHz 입력 + 1.5s Pre-roll Ring Buffer
│   │   ├── playback.py          # 24kHz->16kHz Flushable 출력 큐 + 차임벨
│   │   └── media.py             # 로컬 음악 재생/덕킹/일시정지 제어
│   ├── wakeword/
│   │   ├── base.py              # WakeWordEngine 추상 인터페이스 (교체 가능)
│   │   ├── vad.py               # Silero VAD 1차 게이트
│   │   └── sherpa_kws.py        # sherpa-onnx 한국어 커스텀 KWS 구현
│   ├── hardware/
│   │   └── xvf3800.py           # pyusb 기반 LED / DOA / 채널 설정 / HID Mute 감시
│   ├── ai/
│   │   └── gemini_live.py       # google-genai Live API 세션, VAD 설정, Tool 라우터
│   └── tools/
│       ├── local_tools.py       # 볼륨(wpctl), 미디어, 타이머, end_conversation
│       ├── philips_hue.py       # Philips Hue 로컬 Bridge 비동기 제어 (On/Off/밝기/색상)
│       ├── mcp_bridge.py        # Streamable HTTP MCP 클라이언트 + 2단계 확인 가드
│       └── rakazo_bridge.py     # Rakazo 비동기 위임 + 완료 알림 모니터
├── ops/
│   ├── monitor.py               # Zero-dependency Pi 5 리소스·온도·전원·서비스 헬스체크
│   └── hardware_spec.yaml       # Pi 5 + XVF3800 하드웨어 사양 및 경고 임계값 단일 명세
└── deploy/
    ├── 99-respeaker-xvf3800.rules
    └── ai-speaker.service
```

### 5.1 시스템 리소스·온도 헬스체크 (`ops/monitor.py` & `hardware_spec.yaml`)
기존 `ref/AiSpeaker`의 Zero-dependency 모니터링 도구(`monitor.py`)를 계승·확장하여 로컬(Pi 5 직접 실행) 및 원격(맥북 SSH `--host rpi5`) 모두에서 운영 상태를 점검합니다.
- **수집 지표 및 임계값 (`hardware_spec.yaml`)**:
  - **온도 (`vcgencmd measure_temp`)**: `≥ 70.0°C` WARNING / `≥ 80.0°C` CRITICAL
  - **CPU 사용량**: `≥ 80.0%` WARNING
  - **RAM 사용량**: `≥ 85.0%` WARNING
  - **Disk 사용량**: `≥ 90.0%` WARNING
  - **확장 점검 항목**: `vcgencmd get_throttled`(저전압/스로틀링 감시), `systemctl --user is-active ai-speaker`, XVF3800 USB 연결(`2886:001a`) 및 `agent-messenger-mcp (:8765)` 생존 여부
- **실행 모드**: 단발 헬스 리포트(`python3 ops/monitor.py`), 스펙 요약(`--spec`), 실시간 감시(`--watch 5`)

### 설정 파일 초안 (`config.yaml`)
```yaml
audio:
  device_match: "reSpeaker XVF3800"
  input_sample_rate: 16000
  input_channel: 0                 # Phase 0에서 HW AEC+Beamforming 채널 검증 후 확정
  output_sample_rate: 24000
  preroll_ms: 1500
  output_chunk_ms: 40

wakeword:
  engine: "sherpa-onnx"
  vad_enabled: true
  keywords:
    - text: "헤이 버니"            # 추후 확정할 한국어 커스텀 호출어
      boost: 2.0
      threshold: 0.35

gemini:
  model: "gemini-4-live"
  api_version: "v1beta"
  voice: "Aoede"
  vad:
    disabled: false
    start_sensitivity: "HIGH"
    end_sensitivity: "LOW"
    prefix_padding_ms: 150
    silence_duration_ms: 600
  no_speech_timeout_sec: 6
  followup_timeout_sec: 12
  max_session_sec: 300

mcp_servers:
  - name: "kakaotalk"
    url: "http://127.0.0.1:8765/mcp"
    require_confirmation:
      - "kakaotalk_send_message"

rakazo:
  enabled: true
  base_url: "http://127.0.0.1:3100"   # Pi 5 로컬 또는 원격 호스트(m8 등) URL
  poll_interval_sec: 3

philips_hue:
  enabled: true
  host: ""                            # Hue Bridge 로컬 IP (.env의 HUE_HOST에서 로드)
  default_light_id: 3
```

---

## 6. 단계별 구현 로드맵

| 단계 | 목표 | 핵심 검증 항목 |
|---|---|---|
| **Phase 0** | 하드웨어·OS 정비 | `99-respeaker-xvf3800.rules` 적용, `xvf_host`/`pyusb`로 2ch 매핑·LED·DOA 검증, Python venv 구성 |
| **Phase 1** | 핵심 음성 대화 MVP | XVF3800 ↔ `gemini-4-live` 양방향 오디오 스트리밍, 한국어 응답 지연 및 **Barge-in(Flush + HW AEC)** 실측 |
| **Phase 2** | Wake Word & UX 완성 | `sherpa-onnx` 한국어 커스텀 호출어 + Silero VAD + Pre-roll + 상태 머신 + LED/DOA + 차임벨 + Audio Focus |
| **Phase 3** | MCP · Rakazo · Hue 연동 | `agent-messenger-mcp (:8765/mcp)` 연결(조회 + 발송 2단계 확인), Philips Hue 조명 제어(On/Off/밝기/색상), 로컬 볼륨/미디어/타이머, Rakazo 비동기 위임 |
| **Phase 4** | 상시 운영 안정화 | `systemd --user` + `linger` 등록, `ops/monitor.py` & `hardware_spec.yaml` 헬스체크 구성, 재부팅·네트워크 단절 자동 복구, 세션 비용/토큰 로깅 |

---

## 7. 구현 착수 전 확정 필요 사항 (Open Decisions)

1. **한국어 커스텀 호출어 최종 문구** (예: `"헤이 버니"`, `"맥스버니야"` — 3~4음절 권장, 오인식률 실측 후 `threshold` 조정)
2. **Rakazo 연동 대상 호스트**: Pi 5에서 컨테이너를 재기동해 `127.0.0.1:3100`으로 연결할지, 다른 서버(예: `m8` / Tailscale)의 Rakazo API를 연결할지, 그리고 인증 방식(API Key / 세션 토큰)
3. **원하는 음성 페르소나/톤**: Gemini Live 음성(Voice) 선택 및 시스템 프롬프트 성향(간결한 비서형 vs 친근한 대화형)
