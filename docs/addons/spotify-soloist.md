# 애드온 #1: Spotify (Soloist + Web API) 음악 재생 연동

> **[핵심 요약]** 리버스 엔지니어링 기반 비공식 클라이언트 대신 **100% Spotify 공식 구성**으로 라즈베리파이 AI 스피커에 음악 재생 기능을 붙였습니다. 곡 검색은 **Spotify Web API**(앱 키), 실제 고음질 재생은 라즈베리파이용 공식 헤드리스 플레이어 **Spotify Soloist**(Soloist API 키)로 역할을 분리하고, 로컬 WebSocket으로 Audio Focus(대화 중 자동 일시정지/재개)를 구현했습니다.

---

## 1. 아키텍처 배경 및 역할 분리 (Context & Overview)

초보자가 Spotify API를 붙일 때 가장 많이 헷갈리는 지점은 **"왜 키가 2세트 필요한가?"**입니다. Spotify는 **곡 검색**과 **실제 스피커 재생**을 서로 다른 시스템으로 분리해 제공합니다.

| 구성 요소 | 사용하는 키 | 역할 (쉬운 비유) | 할 수 있는 것 / 없는 것 |
|---|---|---|---|
| **Spotify Web API** | 앱 키 (`Client ID` + `Client Secret`) | **도서관 검색대** (찾기 전담) | ✅ `"아이유 밤편지"` → 고유 URI(`spotify:track:...`) 검색<br>❌ 스피커로 직접 소리 재생 불가 |
| **Spotify Soloist** | Soloist API 키 (`spak_...`) | **오디오 플레이어** (재생 전담) | ✅ 암호화된 고음질 스트림 수신·복호화·스피커 출력<br>❌ 제목으로 곡 검색 불가 (URI를 넘겨받아 재생) |

```mermaid
flowchart LR
    User["사용자\n'아이유 밤편지 틀어줘'"] --> AI["ai-speaker.service\n(Python)"]
    AI -->|"1. 곡 검색\n(Client ID / Secret)"| WebAPI["Spotify Web API\n/v1/search"]
    WebAPI -->|"2. spotify:track:... URI"| AI
    AI -->|"3. 로컬 WebSocket\nws://127.0.0.1:9090"| Soloist["spotify-soloist.service\n(Spotify 공식 플레이어)"]
    Soloist -->|"4. 스트림 재생\n(Soloist API Key)"| PW["PipeWire -> XVF3800 스피커"]
```

---

## 2. 대안 검토 및 선택 이유 (Design Decisions & Trade-offs)

| 비교 항목 | `librespot` / `go-librespot` | Headless Chromium + Web Playback SDK | **Spotify Soloist + Web API (채택)** |
|---|---|---|---|
| **공식 지원 여부** | 커뮤니티 리버스 엔지니어링 | 공식 SDK (단, 브라우저 의존) | **100% Spotify 공식 CLI 클라이언트** |
| **리소스 / 안정성** | 가벼움, 정책 변경 시 깨질 위험 | Chromium + Xvfb + DRM 설정 복잡 | 단일 ARM64 바이너리, PipeWire 네이티브 지원 |
| **로컬 제어 API** | 일부 포크만 지원 | 직접 래핑 필요 | **내장 로컬 WebSocket API (`127.0.0.1:9090`)** |
| **주의 사항** | 비공식 프로토콜 주의 필요 | 메모리 사용량 높음 | 90일마다 바이너리 갱신 필요 (월간 타이머로 자동화) |

---

## 3. 핵심 동작 흐름 (Core Flow)

### 3.1 음성으로 음악 검색 및 재생
1. 사용자가 **"헤이 버니, 아이유 밤편지 틀어줘"**라고 말하면 Gemini가 `spotify_play(query="아이유 밤편지", kind="track")` 도구를 호출합니다.
2. `SpotifyWebApiClient`가 `Client Credentials` 토큰을 자동 발급·캐싱해 공식 `GET /v1/search`로 가장 일치하는 곡의 `spotify:track:...` URI를 찾습니다.
3. `SoloistClient`가 로컬 WebSocket(`ws://127.0.0.1:9090`)으로 `play` 명령과 URI를 전송합니다.
4. AI가 곡명과 아티스트를 짧게 안내한 뒤 `end_conversation`으로 세션을 닫아 음악이 깔끔하게 이어집니다.

### 3.2 Audio Focus (대화 중 자동 일시정지 · 복귀)
- 음악이 재생 중일 때 `"헤이 버니"`를 부르면, 오케스트레이터가 로컬 WebSocket으로 Soloist에 `pause`를 보냅니다(네트워크 왕복 없이 5ms 이내 반응).
- 대화가 끝나 `IDLE`로 돌아오면 자동으로 `play`를 보내던 곡을 이어서 재생합니다.
- 단, 사용자가 직접 *"음악 멈춰줘"*를 요청했거나 로컬 음악(`dream.mp3`)을 재생한 경우에는 자동 재개를 취소합니다.

### 3.3 지원 음성 도구
- `spotify_play`: 곡(`track`), 아티스트(`artist`), 앨범(`album`), 플레이리스트(`playlist`) 검색 및 즉시 재생
- `spotify_control`: `pause`, `resume`, `next`, `prev`, `volume`, `shuffle_on/off`, `repeat_track/context/off`, `add_to_queue`, `status`(현재 곡 조회)

---

## 4. 설치 및 연동 방법 (Quick Setup)

### Step 1. Spotify for Developers 키 발급 (Premium 계정 필요)
1. [Spotify for Developers Dashboard](https://developer.spotify.com/dashboard)에서 **Soloist API Key**(`spak_...`)를 발급받습니다.
2. 같은 대시보드에서 **Create app**으로 앱을 생성합니다 (`Web API` 체크, Redirect URI는 `http://127.0.0.1:8888/callback`).
3. 생성된 앱의 **Settings**에서 `Client ID`와 `Client Secret`을 확인합니다.

### Step 2. 라즈베리파이 5에 Soloist 설치 및 키 등록
```bash
# 1. 공식 ARM64 바이너리 설치 (월간 자동 업데이트 스크립트 겸용)
./ops/update_soloist.sh

# 2. Soloist API 키 저장 (입력 후 Ctrl+D 또는 파이프 전달)
~/.local/bin/soloist setup-api-key --data-dir ~/.local/share/soloist

# 3. systemd --user 서비스 + 90일 자동 갱신 타이머 등록 (deploy.sh 실행 시 자동 처리)
systemctl --user enable --now spotify-soloist.service
systemctl --user enable --now spotify-soloist-update.timer
```

### Step 3. 최초 1회 Spotify Connect 연결 및 `.env` 설정
1. 같은 Wi-Fi에서 휴대폰/PC Spotify 앱을 열고 기기 목록에서 **`Bunny Speaker`**를 한 번 선택해 로그인 세션을 연결합니다.
2. 라즈베리파이의 `.env` 파일에 앱 키를 입력하고 서비스를 재시작합니다.
   ```env
   SPOTIFY_CLIENT_ID=<your_client_id>
   SPOTIFY_CLIENT_SECRET=<your_client_secret>
   ```
   ```bash
   systemctl --user restart ai-speaker.service
   ```

> **90일 만료 자동 관리**: 공식 `soloist` 바이너리는 보안 정책상 90일마다 만료됩니다. `spotify-soloist-update.timer`가 매달 1회 최신 공식 바이너리를 자동 다운로드하고 서비스를 재시작하므로 별도 수동 관리가 필요 없습니다.
