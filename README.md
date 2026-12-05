# VLM-Guided Cube-Sorting Robot Agent

🥇 **1st Place, Capstone Project — 2026 AI/SW Industry-Academia Global Program (Menlo Research, Singapore)**

시뮬레이션 창고에서 로봇이 컨베이어(A)의 색상 큐브를 집어 맞는 목적지 패드(B/C/D/E)로
분류·배달하는 챌린지. 제한시간 10분 내 **큐브 12개 배달** (타 팀 평균 2~3개).

- 프로젝트 작업 기록 (Notion): [워크숍·캡스톤 진행 노트](https://wonderful-workshop-1dd.notion.site/AI-SW-36e8b7b9cfed80eb8f72fee3baca8bc1)

> ⚠️ 이 코드는 워크숍 주최측(Menlo Research / Asimov Inc.)이 제공한 시뮬레이터와
> `menlo_runner` SDK 위에서 동작하며, 스타터 스캐폴드를 기반으로 팀이 전략·구현을
> 작성했다. 단독 실행은 불가능하고, 설계와 구현 방식을 보여주기 위한 코드다.

## 문제 조건 (Level 1)

- 큐브·패드의 정확한 좌표나 entity ID 사용 금지 — 관찰로 추정한 좌표만 허용
- 잘못된 패드에 배달하면 벤치마크 **즉시 종료**
- LLM은 상위 행동(search/navigate/pick/place/recover...)만 선택, 실제 제어는 결정적 코드가 수행

## 핵심 설계 결정

**1. 색상 추종을 버리고 VLM 사인 판독으로 항법.**
색 blob은 파란 큐브/파란 패드/파란 구조물을 구분하지 못해 로봇을 반복적으로 엉뚱한
곳으로 끌고 갔다. 색은 오직 pick 직후 held cube 색 확인에만 쓰고, 탐색·이동·도착
판정은 전부 VLM이 읽은 표지판 알파벳(A~E) + 좌표 + 스킬의 거리 판정으로 처리.

**2. VLM 호출 파이프라인화 — 회전을 멈추지 않는 스캔.**
기존 "회전→정지→VLM 판독 대기" 반복은 탐색에만 수 분이 걸렸다. 회전하면서 프레임을
비동기 태스크로 던지고 완료된 응답만 비차단으로 소비하도록 바꿔, 스캔 시간을
"한 바퀴 회전(~15초) + VLM 꼬리"로 단축. 이 속도 개선이 12개 배달의 핵심.

**3. 시뮬레이터 에러 메시지를 무료 거리 센서로 재활용.**
`pick_entity` 실패 메시지의 "X.XXm > 1.20m"는 최근접 큐브까지의 실측 거리 →
접근 피드백 루프에 사용. `place_entity`의 "pallet 1.2m 이내" 성공 판정 자체를
배달 도착 센서로 사용(0.7m 스텝 프로브).

**4. 오배달 = 즉시 탈락이므로 place는 좌표 게이트를 통과할 때만.**
A(컨베이어) 반경, 다른 패드의 알려진 좌표 반경 안에서는 place 금지. 배달 성공
위치는 ground truth로 각인해 이후 배달은 해당 좌표로 직행.

**5. 방어적 제어 계층.**
go_to가 인식 못 하는 장애물(밑이 뚫린 격자 선반)의 no-go zone 우회 경로 계획,
넘어짐(fallen) 감지, 타임아웃 재시도 래퍼, LLM 응답 불능 시 결정적 fallback 정책.

## 아키텍처

```
observe (camera + robot status + VLM sign reading)
  → decide (LLM: 상위 행동 선택 / 실패 시 결정적 정책)
  → act (안전 주행 계층: no-go zone 회피, x-limit, 좌표 게이트)
  → verify & update memory (pad ray/좌표 각인, 실패 스트릭 추적)
```

## 기술 스택

Python (asyncio) · VLM/LLM API (Qwen3.6-35B, MiniMax-M3) · OpenCV 색 검출 · 시뮬레이터 SDK

## 파일

`cube_sorting_agent.py` 한 개다. 관찰·판단·행동·검증 루프와 안전 주행 계층이
모두 이 파일에 들어 있다. 주최측 `menlo_runner` SDK를 import 하므로 단독 실행은
되지 않는다.
