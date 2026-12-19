# Raspberry Pi 5 + XVF3800 AI Speaker

Raspberry Pi 5 + Seeed Studio **reSpeaker XVF3800 4-Mic Array**(스피커 직결, HW AEC) 기반의 한국어 AI 스피커입니다.

## 문서 (Documentation)
- **기본 설계 & 연동 구조**: [Raspberry Pi 5와 Gemini Live API 기반 AI 스피커 기본 설계 및 연동 구조](https://madmaxbunny.github.io/posts/208-raspberry-pi5-gemini-live-ai-speaker-architecture/) *(상세 기술 명세: [DESIGN.md](DESIGN.md))*
- **애드온 기능 문서**:
  - [애드온 #1: Spotify Soloist와 공식 Web API 음악 재생 연동](https://madmaxbunny.github.io/posts/209-ai-speaker-addon-spotify-soloist-integration/)
  - [애드온 #2: 블루투스 스피커 환경 실시간 지연 보정 및 AI 에코 제거 (GCC-PHAT + DTLN-AEC)](https://madmaxbunny.github.io/posts/210-ai-speaker-addon-bluetooth-neural-aec/)

## 주요 기능
- **Gemini Live API (`gemini-4-live`)**: 16kHz PCM 입력 / 24kHz PCM 출력 양방향 실시간 음성 대화, 서버 자동 VAD, 네이티브 Barge-in(말 끊기 시 출력 큐 즉시 Flush)
- **로컬 한국어 커스텀 Wake Word (`sherpa-onnx` + `Silero VAD`)**: 100% 오프라인 오픈소스(무료/만료 없음), `config.yaml`에서 호출어 자유 변경 + 블루투스 환경 듀얼 채널 하이브리드(`FL` 선형 마이크 + `GCC-PHAT` 실시간 지연 보정 + `DTLN-AEC-128` ONNX) 에코 제거
- **XVF3800 하드웨어 제어 (`pyusb`)**: 12x RGB LED 상태 표시(`IDLE/LISTENING/THINKING/SPEAKING/MUTED`), DOA 각도 조회, 채널 매핑 점검, 물리 Mute 버튼 감지
- **연동 도구 (Fast/Heavy 2계층)**:
  - **로컬 도구**: 볼륨 조절(`wpctl`), 로컬 음악 재생/덕킹(Audio Focus), 타이머, 현재 시각, 대화 종료
  - **Philips Hue**: 로컬 브리지 REST API 기반 On/Off · 밝기 · 색상 제어
  - **Spotify Soloist + 공식 Web API**: 공식 헤드리스 Spotify Connect 재생(`ws://127.0.0.1:9090`) + 곡/아티스트 구조화 검색 + Audio Focus
  - **MCP 브리지**: 공식 Streamable HTTP MCP 서버 연동 및 외부 발송 도구 2단계 음성 확인 가드레일
  - **Rakazo 브리지**: 복합 작업 비동기 위임 및 완료 시 IDLE 상태 음성 브리핑
- **운영 모니터링 (`ops/monitor.py`)**: Zero-dependency 온도·전원(`vcgencmd get_throttled`)·CPU·RAM·Disk·USB·서비스 헬스체크

## 빠른 시작 (Raspberry Pi 5 배포)

```bash
# 1. 프로젝트 동기화 + udev 규칙 + venv + systemd --user 등록
chmod +x deploy.sh
./deploy.sh

# 2. 라즈베리파이에서 API 키 설정
ssh rpi5 'nano /home/khlim/AI/ai-speaker/.env'

# 3. 로컬 한국어 KWS + Silero VAD 모델 다운로드
ssh rpi5 'cd /home/khlim/AI/ai-speaker && .venv/bin/python ops/download_models.py'

# 4. 하드웨어 진단 테스트 (XVF3800 USB, LED, DOA, 오디오 장치 확인)
ssh rpi5 'cd /home/khlim/AI/ai-speaker && .venv/bin/python -m ai_speaker.main --check-hw'

# 5. 웨이크워드 없이 즉시 대화 테스트 (Phase 1 MVP 모드)
ssh rpi5 'cd /home/khlim/AI/ai-speaker && .venv/bin/python -m ai_speaker.main --no-wakeword'

# 6. 상시 서비스 시작 & 상태 모니터링
ssh rpi5 'XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user restart ai-speaker'
python3 ops/monitor.py --host rpi5
```

## 로컬 단위 테스트
```bash
pytest -v
```
