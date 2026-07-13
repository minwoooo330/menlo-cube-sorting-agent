from __future__ import annotations

"""Menlo AI 로봇 분류 챌린지용 Level 1 프로젝트 시작 파일입니다.

이 파일은 완성된 해답이 아니라 시작 파일입니다.

지원 코드 섹션은 반복해서 작성할 필요가 없는 작은 래퍼와 자료 구조를 제공합니다.
필요하면 읽고 수정할 수 있지만, 대부분의 팀은 지원 코드를 크게 바꾸지 않는 편이 좋습니다.
학생 TODO 섹션은 팀이 수정하고, 개선하고, test하고, presentation에서 설명해야 하는 부분입니다.

실행 설정:
- 기본 run(ctx)는 round1, round2, round3 또는 manual 시간을 묻습니다.
  라운드 제한 시간은 각각 5분, 10분, 15분이며, 모든 라운드는 최대 12개
  cube delivery에서 자동으로 멈춥니다.
- 일반 연습에서는 Enter를 눌러 round2를 사용하고 evaluation setup option은
  비워 두세요. 그러면 현재 scene과 robot pose를 그대로 사용합니다.
- 공통 평가 조건으로 연습할 때는 지정된 round와 1~50 사이 option 번호를
  입력하세요. Starter가 cube_color_order_key를 출력하고, viewer에서 해당
  key를 적용/reset한 뒤 결정된 시작 위치로 robot을 이동합니다.
- manual을 입력하면 원하는 제한 시간을 초 단위로 직접 입력할 수 있습니다.

Level 1 규칙: scene_state와 정확한 entity ID는 사용할 수 없습니다. Coordinate go_to는
학생 시스템이 관찰로 추정하거나 기록한 좌표에만 사용할 수 있습니다.

--- 팀 전략 요약(발표 참고) ---
- 색상(HSV)은 오직 pick 시점의 held cube 색 확인에만 쓴다. 탐색·이동·도착 판정은
  전부 VLM 알파벳(사인) + 좌표 + 스킬 자체의 거리 판정으로 한다. 이유: 색 blob은
  파란 cube/파란 pad/파란 구조물을 구분하지 못해(Level 2 노트북이 지적한 과제)
  실측에서 반복적으로 로봇을 엉뚱한 곳으로 끌고 갔다.
- 거리 센서 두 개를 시뮬레이터가 공짜로 준다(에러 메시지로 확인):
  pick_entity 실패 = "X.XXm > 1.20m"(최근접 cube 거리) → A 접근 피드백 루프에 사용.
  place_entity 성공 조건 = pallet 1.2m 이내 → 배달 도착 센서로 사용(프로브).
- Workshop 1: 잘못된 pad에 배달하면 분류 벤치마크가 '즉시 종료'된다 →
  place는 반드시 좌표 게이트(_place_gate)를 통과할 때만.
- Workshop 3 Part A(좌표 기반 내비)가 골격: heading은 VLM 사인으로, 이동은 go_to로.
"""

import asyncio
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any

from menlo_runner.completion import (
    DEFAULT_MAX_DELIVERED_CUBES,
    DEFAULT_ROUND,
    ROUND_TIME_LIMITS_S,
    CompletionConfig,
    CompletionTimeout,
    CompletionTracker,
    completion_config_for_round,
)
from menlo_runner.llm import ask_vlm, call_llm
from menlo_runner.perception import compress_jpeg, detect_color_blobs
from menlo_runner.programs.evaluation_setup import (
    DEFAULT_OBSTACLE_CLEARANCE_M,
    ROUND_OPTION_COUNT,
    apply_clear_round_start_from_layout,
    choose_round_evaluation_setup,
    go_to_start_position,
    normalize_round_name,
    reload_current_scene,
    validate_setup_option,
)
from menlo_runner.scene import delivered_cube_ids, held_cube_info


# ---------------------------------------------------------------------------
# 지원 코드: 공통 과제 정의와 필수 LLM 결정 형식
# ---------------------------------------------------------------------------
# 과제 문장은 고정합니다. 목표는 cube 색상 순서와 시작 위치가 달라져도
# 소스 코드 변경 없이 처리하는 하나의 agent를 만드는 것입니다.
TASK = "Find and sort cubes from the source area into their matching destination pads."

# Notebook/Python starter에서 사용할 LLM 모델 선택입니다.
# 이 값을 바꾸거나 실행 전에 환경 변수/.env의 MENLO_LLM_MODEL을 설정하세요.
APPROVED_LLM_MODELS = (
    "minimaxai/minimax-m3",
    "qwen/qwen3.6-35b-a3b",
)
LLM_MODEL = os.environ.setdefault("MENLO_LLM_MODEL", "minimaxai/minimax-m3")
VLM_MODEL = os.environ.setdefault("MENLO_VLM_MODEL", "qwen/qwen3.6-35b-a3b")

# 고정 표지판 정보는 사용할 수 있습니다. 단, 이를 정확한 coordinate나 entity ID로
# 바꾸지 말고 관찰을 해석하는 데만 사용하세요.
DESTINATION_SIGN_RULES = {
    "red": "B",
    "green": "C",
    "blue": "D",
    "yellow": "E",
}
SIGNAGE_NOTE = (
    "A는 conveyor/cube source area이며 destination이 아닙니다. "
    "Destination sign은 B red, C green, D blue, E yellow입니다."
)

# LLM은 아래 set에서 상위 단계 행동을 선택해야 합니다. 원시 속도 명령을
# 직접 출력하지 말고, 결정적 코드가 결정을 robot 행동으로 변환해야 합니다.
ALLOWED_NEXT_ACTIONS = {
    "search_cube",
    "navigate_to_cube",
    "pick_cube",
    "search_pad",
    "navigate_to_pad",
    "place_cube",
    "return_to_source",
    "recover",
    "skip_target",
    "stop",
}


@dataclass
class AgentDecision:
    """LLM이 반환하고 코드가 검증한 상위 단계 결정입니다."""

    next_action: str
    target_color: str | None = None
    reason: str = ""
    recovery_strategy: str | None = None


@dataclass
class AgentMemory:
    """observe-decide-act cycle 사이에 agent가 유지하는 상태입니다.

    간단하게 시작한 뒤, 팀 전략에 필요한 field를 추가하세요. 예: target history,
    failed location, scan result, confidence score, held-object estimate 등.
    """

    delivered_count: int = 0
    held_color: str | None = None
    active_color: str | None = None
    stage: str = "need_cube"
    search_turns: int = 0
    failed_attempts: dict[str, int] = field(default_factory=dict)
    completed_colors: list[str] = field(default_factory=list)
    skipped_colors: list[str] = field(default_factory=list)
    logs: list[dict[str, Any]] = field(default_factory=list)

    # --- Level 1 전략용 추가 상태 ---
    # pad별 관측 방향: known_pad_rays[pad_key] = (origin_x, origin_y, dir_deg).
    # origin에서 dir_deg 방향으로 전진하면 그 pad에 닿는다(사인 관측으로 얻음).
    known_pad_rays: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # 지면거리 추정으로 만든 '미확정' pad 좌표(스캔 부산물, 초기 go_to 목표용).
    pad_estimates: dict[str, list[float]] = field(default_factory=dict)
    # 배달에 '실제로 성공한' 로봇 위치(ground truth). 이후 배달은 여기로 go_to 직행.
    known_pad_positions: dict[str, list[float]] = field(default_factory=dict)
    failed_pick_streak: int = 0
    failed_place_streak: int = 0
    failed_nav_streak: int = 0   # pad 배달 시도가 통째로 실패한 횟수(방향 폐기 판정용)
    source_xy: list[float] | None = None   # A(컨베이어) 복귀 좌표
    # A는 길쭉한 구조물이라 한 점만으로는 'A 근처 place 금지' 가드가 뚫린다.
    # 스폰점 + 역대 pick 위치를 A 관측점으로 누적하고 최소 거리로 가드한다.
    a_points: list[list[float]] = field(default_factory=list)
    detour_side: int = 1   # 막힘 우회 시 좌/우 교대용 부호
    # A 확정 시점의 로봇 heading(= 컨베이어 cube를 바라보는 방향). 복귀 go_to의 도착
    # 방향은 임의라, 이 값으로 돌려세워야 pick 재시도 전진이 cube 쪽을 향한다.
    source_heading_deg: float | None = None
    # go_to가 인식 못 하는 장애물(밑 뚫린 격자 선반 등)의 출입 금지 영역.
    # (min_x, min_y, max_x, max_y) AABB 목록 — 시작 시 수동 목록+scene_layout에서 채움.
    no_go_zones: list[tuple[float, float, float, float]] = field(default_factory=list)


@dataclass
class Observation:
    """LLM과 실행 코드에 전달할 간결한 관찰입니다."""

    robot_status: Any
    detections: list[Any]
    note: str = ""
    vlm_summary: str = ""


@dataclass(frozen=True)
class ScannedDetection:
    """해당 camera frame을 얻을 때 사용한 head pose가 함께 기록된 color detection입니다.

    이 구조는 특정 strategy에 묶이지 않도록 의도적으로 중립적입니다. Level 1 팀은 coordinate estimate에 full bearing을 사용할 수 있고, Level 2 팀은 closed-loop visual centering에 사용할 수 있습니다. 필요하면 confidence, target type, depth field를 추가하세요.
    """

    color: str
    angle_deg: float
    blob_area: int
    centroid: tuple[int, int]
    bbox: tuple[int, int, int, int]
    head_yaw: float
    head_pitch: float

    @property
    def full_bearing_deg(self) -> float:
        """대략적인 body-relative bearing입니다. Image angle에 head yaw를 더합니다."""
        return self.angle_deg + math.degrees(self.head_yaw)


def parse_agent_decision(text: str) -> AgentDecision | None:
    """필수 structured LLM JSON output을 parse하고 validate합니다.

    minimax 같은 추론형 모델은 <think> 블록이나 설명 문장을 덧붙이기도 하므로,
    여러 방식으로 JSON 객체를 뽑아 시도합니다.
    """
    import re

    # 추론형 모델의 <think>...</think> 사고 과정을 제거한다.
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    candidates: list[str] = []
    # 1) ```json ... ``` 코드펜스 안을 우선.
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.append(fence.group(1))
    # 2) "next_action"을 포함한 (중첩 없는) JSON 객체들. 사고 과정의 다른 중괄호를 피한다.
    candidates += re.findall(r"\{[^{}]*\"next_action\"[^{}]*\}", cleaned, re.DOTALL)
    # 3) 최후: 첫 { ~ 마지막 }.
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        candidates.append(cleaned[start : end + 1])

    for blob in candidates:
        try:
            data = json.loads(blob)
        except json.JSONDecodeError:
            continue
        next_action = data.get("next_action")
        if isinstance(next_action, str):
            next_action = next_action.strip()
        if next_action not in ALLOWED_NEXT_ACTIONS:
            continue
        target_color = data.get("target_color")
        if not isinstance(target_color, str):
            target_color = None
        return AgentDecision(
            next_action=next_action,
            target_color=target_color,
            reason=str(data.get("reason", "")),
            recovery_strategy=data.get("recovery_strategy"),
        )
    return None


def build_decision_context(
    task: str,
    observation: Observation,
    memory: AgentMemory,
    last_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Robot state를 LLM에 전달하기 좋은 간결한 text context로 변환합니다.

    VLM을 명시적으로 사용하는 경우가 아니라면 raw image는 이 text context에 넣지 마세요. LLM은 다음 high-level step을 고를 만큼의 정보만 받고, low-level control과 safety는 code가 처리해야 합니다.
    """
    visible = [
        {
            "color": detection.color,
            "angle_deg": detection.angle_deg,
            "full_bearing_deg": round(getattr(detection, "full_bearing_deg", detection.angle_deg), 1),
            "blob_area": detection.blob_area,
            "bbox": detection.bbox,
        }
        for detection in observation.detections
    ]
    return {
        "task": task,
        "visible_targets": visible,
        "held_color": memory.held_color,
        "active_color": memory.active_color,
        "stage": memory.stage,
        "delivered_count": memory.delivered_count,
        "completed_colors": memory.completed_colors,
        "skipped_colors": memory.skipped_colors,
        "failed_attempts": memory.failed_attempts,
        "last_result": last_result,
        "note": observation.note,
        "signage_note": SIGNAGE_NOTE,
        "vlm_summary": observation.vlm_summary,
    }


# ---------------------------------------------------------------------------
# 지원 코드: project 규칙에 맞는 SDK wrapper
# ---------------------------------------------------------------------------
# 이 래퍼들은 프로젝트 규칙에 맞는 input을 노출합니다. 아래 progress helper는
# completion과 robot이 cube를 들고 있는지 추적할 수 있도록 허용됩니다.
# Ground-truth coordinate, 정확한 target ID, global asset map은 추가하지 마세요.

async def get_robot_status(ctx: Any) -> Any:
    """Robot pose, motion status, neck state를 읽습니다."""
    return await ctx.state("robot_status")


async def get_camera_frame(
    ctx: Any,
    *,
    compressed: bool = False,
    max_width: int = 800,
    quality: int = 70,
) -> bytes:
    """POV camera frame을 가져오며, VLM용으로 resize/re-encode할 수 있습니다."""
    jpeg = await ctx.get_vision("pov")
    if compressed:
        return compress_jpeg(jpeg, max_width=max_width, quality=quality)
    return jpeg


async def get_delivered_count(ctx: Any) -> int:
    """공통 workshop progress helper로 delivered cube 수를 셉니다."""
    return len(await delivered_cube_ids(ctx))


async def get_held_cube_info(ctx: Any) -> dict[str, str] | None:
    """Robot이 cube를 들고 있으면 현재 held cube id/color를 반환합니다."""
    held = await held_cube_info(ctx)
    return {"entity_id": held[0], "color": held[1]} if held else None


def build_signage_vlm_prompt(held_color: str | None = None) -> str:
    """고정 warehouse signage를 읽기 위한 strategy-neutral prompt를 만듭니다."""
    target = ""
    if held_color in DESTINATION_SIGN_RULES:
        target = f" Robot이 {held_color} cube를 들고 있으므로 target destination sign은 {DESTINATION_SIGN_RULES[held_color]}입니다."
    return (
        "이 robot camera frame에 보이는 warehouse sign을 읽으세요. "
        f"{SIGNAGE_NOTE} "
        "보이는 sign letter, color, 대략적인 left/center/right 위치, confidence를 JSON으로 반환하세요."
        + target
    )


async def ask_vlm_about_frame(
    ctx: Any,
    prompt: str,
    *,
    api_key: str,
    compressed: bool = True,
    max_width: int = 800,
    quality: int = 70,
) -> str:
    """Project에서 허용되는 VLM helper로 현재 POV frame에 대해 질문합니다."""
    jpeg = await get_camera_frame(
        ctx,
        compressed=compressed,
        max_width=max_width,
        quality=quality,
    )
    return ask_vlm(jpeg, prompt, api_key=api_key)


async def perceive(ctx: Any) -> list[Any]:
    """현재 camera frame에서 Workshop 2 color-blob detector를 실행합니다."""
    jpeg = await get_camera_frame(ctx)
    return detect_color_blobs(jpeg)


async def set_head(ctx: Any, *, yaw: float | None = None, pitch: float | None = None) -> Any:
    """Walking direction을 바꾸지 않고 camera 방향을 조정합니다."""
    args: dict[str, float] = {}
    if yaw is not None:
        args["yaw"] = yaw
    if pitch is not None:
        args["pitch"] = pitch
    return await ctx.invoke("set_head", args, timeout_s=10)


async def move_velocity(
    ctx: Any,
    *,
    vx: float = 0.0,
    vy: float = 0.0,
    wz: float = 0.0,
    duration_s: float = 1.0,
) -> Any:
    """짧은 body-frame velocity command를 보낸 뒤 멈춥니다."""
    return await ctx.invoke(
        "set_velocity",
        {"vx": vx, "vy": vy, "wz": wz, "duration_s": duration_s},
        timeout_s=30,
    )


async def cancel_action(ctx: Any) -> Any:
    """현재 실행 중인 runtime action을 취소합니다."""
    return await ctx.invoke("cancel", {})


async def pick_nearest_cube(ctx: Any) -> Any:
    """Code가 robot을 시각적으로 충분히 위치시킨 뒤 nearest cube를 집습니다."""
    return await ctx.invoke(
        "pick_entity",
        {"target": {"kind": "entity", "entity_id": "cube"}},
        timeout_s=300,
    )


async def place_nearest_zone(ctx: Any) -> Any:
    """Matching pad에 도달한 뒤 nearest zone에 place합니다."""
    return await ctx.invoke("place_entity", {}, timeout_s=300)


def result_summary(result: Any) -> dict[str, Any]:
    """SDK result를 log하기 쉬운 작은 dictionary로 변환합니다."""
    error = getattr(result, "error", None)
    status = getattr(result, "status", None)
    return {
        "status": str(status) if status is not None else None,
        "error": getattr(error, "message", None) if error else None,
    }


async def scan_head(
    ctx: Any,
    *,
    yaws: tuple[float, ...] = (-0.8, 0.0, 0.8),
    pitch: float = 0.15,
) -> list[Any]:
    """간단한 scan helper입니다. 더 나은 search 전략으로 교체할 수 있습니다."""
    all_detections: list[Any] = []
    for yaw in yaws:
        await set_head(ctx, yaw=yaw, pitch=pitch)
        await asyncio.sleep(0.4)
        for detection in await perceive(ctx):
            all_detections.append(
                ScannedDetection(
                    color=detection.color,
                    angle_deg=detection.angle_deg,
                    blob_area=detection.blob_area,
                    centroid=detection.centroid,
                    bbox=detection.bbox,
                    head_yaw=yaw,
                    head_pitch=pitch,
                )
            )
    return all_detections


# ---------------------------------------------------------------------------
# 구현 helper: 튜닝 상수 (POV 카메라/시뮬레이터 실측 기반)
# ---------------------------------------------------------------------------
# 색상(color)은 오직 pick 시점의 held cube 색 확인에만 쓴다(사용자 확정 원칙).
# A 탐색·이동·cube 찾기·배달은 전부 VLM 알파벳 + 좌표 + pick/place 거리 판정으로만.
# (과거: 색 blob 추종이 파란 원거리 구조물·화면 상단 사인을 cube로 오인해 헤맴.)

# 한 바퀴 회전 스캔 설정. 회전량은 명령값이 아니라 '실측 누적'으로 판정한다
# (시뮬레이터가 명령보다 크게/작게 돌아도 정확히 한 바퀴에서 멈추도록).
SURVEY_STEPS = 12
SURVEY_TURN_WZ = 0.6
SURVEY_TURN_VX = 0.2           # SDK 특성: 회전에는 vx≈0.2 동반 필수(vx=0이면 아예 안 돎)
SURVEY_TURN_DUR = 1.0
SURVEY_MAX_TOTAL_DEG = 380.0

# 안전 주행: raw set_velocity는 장애물 회피가 없어 충돌·전도 위험이 있다.
# 낮은 속도 + 짧은 스텝으로, 부딪혀도 넘어지지 않고 다음 루프에서 멈추게 한다.
SAFE_FWD_VX = 0.18
SAFE_TURN_WZ = 0.45
TURN_VX = 0.2                  # 회전 명령에 반드시 동반해야 하는 전진 성분

# (pick 실패 에러의 "X.XXm > 1.20m"는 cube까지의 무료 거리계 — Phase3 대기 로그와
#  요리조리 생략 판정(_pick_with_retry)에 사용한다.)

# 배달/복귀 정책. 배달의 '도착 센서'는 place_entity 자체다: 시뮬레이터가
# "pallet 1.2m 이내" 판정을 해주므로(place 에러 메시지로 확인), 기하 가드를 통과한
# 지점마다 place를 시도하면 된다 — blob/알파벳 크기 판정보다 빠르고 정확하다.
MIN_PLACE_DIST_M = 1.8         # A에서 이 거리 이내에선 place 금지(pad_A 오배달·회수 방지)
WRONG_PAD_GUARD_M = 1.6        # 목표가 아닌 pad의 알려진 좌표에서 이 이내면 place 금지
RETURN_TO_A_DIST_M = 1.5       # 빈손 + A에서 이보다 멀면 탐색 대신 A 복귀
PAD_APPROACH_OFFSET_M = 1.0    # pad 좌표에서 이만큼 앞당긴 지점을 go_to 목표로
# (pallet 중심으로 go_to하면 pad 위로 걸어 올라가 넘어진다. 1.0m 앞이면 place의
#  1.2m 판정 반경 안이면서 pad에 닿지 않는 안전 거리.)
PLACE_PROBE_STEP_M = 0.7       # place 실패 시 pad 방향으로 이만큼씩 go_to 전진 후 재시도
# (place 성공 반경이 1.2m = 지름 2.4m 창이므로 0.7m 스텝이면 절대 건너뛰지 않는다.)
PLACE_PROBE_MAX_STEPS = 12     # 프로브 한도(ray 기준 A→pad 최대 ~7m 커버)
# 배달 중 A(컨베이어)에서 이보다 멀어지면 목표 방향/좌표가 틀린 것 → 즉시 중단하고
# 재탐색한다. pad는 A를 둘러싸고 가까이(≈2m) 있으므로 이 거리를 넘길 일이 없다.
# (ray 경로의 유일한 거리 안전망 — 방향 고정 전진이 벽까지 가는 것을 여기서 끊는다.)
MAX_DELIVER_DIST_FROM_A_M = 4.5
DETOUR_SIDE_M = 1.2            # 막힘 시 pad 방향 기준 좌/우로 비켜서는 거리
# (배달 중 횡이동 우회는 제거됨 — 사용자 확정: 현 맵에서 시간 손해가 더 큼.
#  A-front 접근(ensure_at_source)의 벨트 옆면 우회만 _sidestep_toward를 사용.)
GO_TO_TIMEOUT_S = 45.0
# go_to가 장애물·전도로 끝나지 못하면 starter 기본 300s를 통째로 날린다("로봇이 아예
# 멈춰버림"의 큰 원인). 짧게 잘라 TimeoutError로 빨리 실패시키고 우회/복구로 넘어간다.

# --- 하드코딩 승인 장애물(no-go zone) ---
# C~D pad 사이의 격자 선반은 밑이 뚫려 있어(기둥 4개) go_to가 '열린 길'로 착각하고
# 파고들다 넘어진다(사용자 실측 + 엔지니어 확인). 엔지니어가 이 장애물에 한해 좌표
# 하드코딩을 승인함 → 여기 등록된 AABB 영역은 이동 목표에서 밀어내고 경로가 지나면
# 모서리 waypoint로 우회한다. 형식: (min_x, min_y, max_x, max_y) — world 좌표.
MANUAL_NO_GO_ZONES: list[tuple[float, float, float, float]] = [
    # 사용자 실측 좌표를 여기에 추가하세요. 예: (1.2, -3.5, 3.0, -0.8),
]
# scene_layout box 장애물 자동 등록 — 기본 OFF(실측 역효과 확인). 벽·컨베이어 같은
# '단단한' 장애물은 go_to 내장 회피가 이미 처리하는데, 자동 등록된 33개 zone 위에
# 우리의 모서리 우회가 겹치면서 오히려 (0.6,-2.5), (-3.9,7.5) 같은 엉뚱한 경유점으로
# 로봇을 끌고 갔다. go_to가 '못 보는' 장애물(밑 뚫린 격자)만 X_MAX_GO_M 하드 리밋과
# MANUAL_NO_GO_ZONES(엔지니어 승인 하드코딩)로 처리한다.
NO_GO_AUTO_FROM_LAYOUT = False
NO_GO_MARGIN_M = 0.35          # 영역 가장자리에서 추가로 띄우는 여유(로봇 반폭+α)
NO_GO_MAX_BOX_AREA_M2 = 40.0   # 이보다 큰 box는 바닥/외벽일 수 있어 제외(맵 전체 봉쇄 방지)

# 격자 테이블 하드 리밋(사용자 실측 + 엔지니어 하드코딩 승인): x ≥ 2.68부터 격자
# 구역이므로 이동 목표가 절대 이 선을 넘지 않는다. 넘어야 할 이동은 x를 경계에
# 고정하고 남은 이동을 y(pad 쪽)로 돌린다. 모든 go_to가 go_to_xy_safe를 거치므로
# 이 한 줄이 전 구간에 적용된다. (pad가 실제로 이 선 동쪽에 있다면 이 값을 조정.)
X_MAX_GO_M = 2.68
X_LIMIT_MARGIN_M = 0.45        # 경계 여유: 로봇 반폭 + 회전 시 팔이 경계를 넘지 않도록
# (사용자 지시: 격자 근처에서 돌 때 팔이 block 구역을 침범해 못 움직이는 것 방지 —
#  x축 방향으로만 여유를 넓힌다. y는 전 구간 동일하게 적용됨.)
PLACE_PROBE_FINE_STEP_M = 0.4  # 목표 pad 1m 이내에서의 잔보폭(pallet에 올라타 넘어짐 방지)
A_EXIT_WAYPOINT_M = 1.5        # A 근처 출발 시 'A 중심→pad 방향' 이만큼 비켜난 경유점

SCAN_HEAD_PITCH = 0.1          # 스캔 시 head pitch(사인이 잘 보이는 각도)
SCAN_VLM_CONCURRENCY = 4       # 스캔 중 동시 VLM 요청 수(파이프라인 — 회전을 안 멈춤)

# 사인 판독 전용 VLM 프롬프트. 공용 build_signage_vlm_prompt는 안내문에 'A는
# conveyor...' 문구가 들어가 VLM이 이를 응답에 인용하면 파서가 '유령 A 사인'으로
# 오인했다(실측: 존재하지 않는 A 방향 -133° 등으로 로봇이 엉뚱한 곳으로 감).
# → 실제로 '보이는' 글자만 JSON 배열로 답하게 강제하고, 없으면 []을 요구한다.
_SIGN_SCAN_PROMPT = (
    "Look at this robot camera image. List ONLY the warehouse sign letters that are "
    "physically visible as signs in this image. Possible letters: A, B, C, D, E. "
    'Reply with ONLY a JSON array like [{"letter":"C","position":"left","size":"small"}] '
    "where position is one of left/center/right (where the sign appears in the frame) "
    "and size is one of small/medium/large (how big the sign appears — large means the "
    "robot is right in front of it). If no sign letter is visible, reply exactly []. "
    "Do not mention letters that are not visible."
)

# B/C/D/E 표지판 글자 → cube 색(배달 pad 매핑에만 사용 — 시각 인식에는 색 미사용).
_SIGN_LETTER_TO_COLOR = {letter: color for color, letter in DESTINATION_SIGN_RULES.items()}


def _largest_of_color(detections: list[Any], color: str | None) -> Any | None:
    matches = [d for d in detections if color is None or d.color == color]
    return max(matches, key=lambda d: d.blob_area) if matches else None


def _largest_any(detections: list[Any]) -> Any | None:
    return max(detections, key=lambda d: d.blob_area) if detections else None


def _parse_sign_size(text: str, letter: str) -> str | None:
    """VLM 응답에서 특정 letter 항목의 size(small/medium/large)를 읽는다.

    letter 항목 주변 ±80자 창에서 크기 단어를 찾는다(위치 파서와 같은 방식).
    못 읽으면 None — 판정은 '멀다'로 보수적으로 처리된다(카메라 기준 threshold라
    Level 1 취지에 부합; 월드 좌표 하드코딩 아님).
    """
    import re

    for m in re.finditer(
        r"[\"']?(?:letter|sign)[\"']?\s*[:=]\s*[\"']" + re.escape(letter.upper()) + r"[\"']",
        text, re.I,
    ):
        window = _json_item_window(text, m.start(), m.end())
        if "large" in window or "big" in window:
            return "large"
        if "medium" in window:
            return "medium"
        if "small" in window:
            return "small"
    return None


def _json_item_window(text: str, start: int, end: int) -> str:
    """letter 매치 지점이 속한 JSON 객체({...}) 범위만 잘라 소문자로 반환한다.

    단순 ±80자 창은 이웃 항목의 position/size를 침범해 오귀속시킨다
    (실측: A 창에 옆 항목 C의 "large"가 걸림) — 객체 경계로 제한한다.
    """
    lo = text.rfind("{", 0, start)
    hi = text.find("}", end)
    if lo == -1:
        lo = max(0, start - 80)
    if hi == -1:
        hi = end + 80
    return text[lo:hi + 1].lower()


async def _front_sign_reading(ctx: Any, letter: str) -> tuple[float, float, str | None] | None:
    """정면 1프레임 VLM으로 특정 사인(A~E)을 읽는다(풀 스캔 없이 ~수 초).

    반환 (world_dir, offset_deg, size) —
    - offset: 화면 내 위치(left +20 / center 0 / right -20). 0 = 정면.
    - size: small/medium/large(None=미판독). large = 표지판 바로 앞(충분히 가까움).
    안 보이면 None.
    """
    api_key = _tokamak_key()
    if not api_key or api_key.startswith("tok_your"):
        return None
    try:
        st = await get_robot_status(ctx)
        jpeg = await get_camera_frame(ctx)
        reply = await asyncio.to_thread(
            ask_vlm, compress_jpeg(jpeg, max_width=640, quality=70),
            _SIGN_SCAN_PROMPT, api_key=api_key,
        )
    except Exception:
        return None
    readings = _parse_sign_readings(reply)
    off = readings.get(letter.upper())
    if off is None:
        return None
    return st.robot.pose.yaw_deg + off, off, _parse_sign_size(reply, letter)


async def _front_sign_dir(ctx: Any, letter: str) -> float | None:
    """`_front_sign_reading`의 방향만 필요한 호출부용 래퍼."""
    reading = await _front_sign_reading(ctx, letter)
    return reading[0] if reading is not None else None


async def _refine_dir_by_sign(ctx: Any, pad_key: str) -> float | None:
    """배달 중 정면 사인으로 방향을 미세보정한다(사용자 절충안: 매 걸음 풀 스캔은
    느리고 무보정 고정 방향은 부정확 → 프레임 1장짜리 저비용 중간)."""
    new_dir = await _front_sign_dir(ctx, pad_key.split("_")[-1])
    if new_dir is not None:
        print(f"  배달({pad_key}): 정면 사인 재확인 → 방향 {new_dir:.0f}°로 보정")
    return new_dir


def _pick_error_distance(res: dict[str, Any]) -> float | None:
    """pick 실패 에러 문자열에서 cube까지의 거리를 파싱한다(무료 거리계).

    시뮬레이터가 "pick failed — too far from cube (5.05m > 1.20m)"처럼 최근접 cube
    거리를 알려준다(실측). 색·VLM 없이 얻는 정확한 거리라서 A 접근 피드백에 쓴다.
    """
    import re

    err = res.get("error") or ""
    m = re.search(r"\(([\d.]+)m\s*>", str(err))
    return float(m.group(1)) if m else None


def _pad_key_for_color(color: str | None) -> str | None:
    letter = DESTINATION_SIGN_RULES.get(color or "")
    return f"pad_{letter}" if letter else None


def _push_goal_outside_landmarks(
    memory: AgentMemory, gx: float, gy: float, *, exclude_pad: str, keep_clear_m: float = 1.0
) -> tuple[float, float]:
    """go_to 목표점이 '알려진 구조물' 반경 안이면 바깥으로 밀어낸다(사용자 확정).

    go_to의 장애물 회피는 '경로'에만 작동한다 — 목표점 자체가 구조물(A 컨베이어,
    pad pallet) 위에 찍히면 관통 경로를 만들거나 밀고 나간다(실측: C가 A 건너편이라
    ray 목표가 A 한가운데 → 로봇이 A를 밀며 전진). 알려진 위치(A 관측점들 + 각인된
    pad 좌표)에서 keep_clear_m 안의 목표를 반경 밖으로 민다. 목표 pad 자체는
    제외한다(place하러 접근해야 하므로).
    """
    landmarks: list[tuple[float, float]] = [(p[0], p[1]) for p in memory.a_points]
    for pk, xy in memory.known_pad_positions.items():
        if pk != exclude_pad:
            landmarks.append((xy[0], xy[1]))
    for px, py in landmarks:
        d = math.hypot(gx - px, gy - py)
        if d < keep_clear_m:
            if d < 1e-6:
                gx, gy = px + keep_clear_m, py
            else:
                gx = px + (gx - px) / d * keep_clear_m
                gy = py + (gy - py) / d * keep_clear_m
    return gx, gy


def _dist_to_a(memory: AgentMemory, x: float, y: float) -> float:
    """(x, y)에서 A(컨베이어)까지의 최소 거리. A는 길쭉해 관측점 여러 개로 가드한다."""
    points = memory.a_points or ([memory.source_xy] if memory.source_xy else [])
    if not points:
        return float("inf")
    return min(math.hypot(x - p[0], y - p[1]) for p in points)


def _is_fallen(status: Any) -> bool:
    """robot_status가 fallen인지 확인한다. 이 시뮬레이터는 재기립 skill이 없어(확인됨)
    fallen이면 이후 pick/place가 영구히 실패한다 — 헛시도 전에 즉시 판별한다."""
    robot = getattr(status, "robot", None)
    value = getattr(robot, "status", None)
    value = getattr(value, "value", value)
    return str(value).lower() == "fallen"


_CACHED_TOKAMAK_KEY: str | None = None


def _tokamak_key() -> str:
    """LLM/VLM용 Tokamak key를 .env에서 한 번만 읽어 캐시합니다."""
    global _CACHED_TOKAMAK_KEY
    if _CACHED_TOKAMAK_KEY is None:
        try:
            from menlo_runner.config import load_config

            _CACHED_TOKAMAK_KEY = load_config().tokamak_api_key or ""
        except Exception:
            _CACHED_TOKAMAK_KEY = ""
    return _CACHED_TOKAMAK_KEY


async def _retry_async(make_coro: Any, *, what: str, retries: int = 2, delay_s: float = 1.0) -> Any:
    """일시적 TimeoutError를 견디도록 async 호출을 재시도한다.

    make_coro는 매 시도마다 새 coroutine을 반환하는 callable이어야 한다(예: lambda).
    """
    last_exc: Exception | None = None
    for attempt in range(1, retries + 2):
        try:
            return await make_coro()
        except CompletionTimeout:
            raise   # 라운드 시간 초과는 재시도 대상이 아니다 — 그대로 전파해 run을 멈춘다.
        except (TimeoutError, RuntimeError) as exc:
            # RuntimeError 포함: SDK가 RPC 무응답을 "tools_call got no reply"류의
            # 런타임 예외로 던진다(실측) — 연결이 잠깐 흔들린 것이라 재시도가 유효하다.
            last_exc = exc
            tail = "재시도" if attempt <= retries else "포기"
            print(f"  [연결] {what} 타임아웃(시도 {attempt}/{retries + 1}) → {tail}")
            if attempt <= retries:
                await asyncio.sleep(delay_s)
    assert last_exc is not None
    raise last_exc


def _parse_sign_readings(text: str) -> dict[str, float]:
    """VLM 응답에서 사인 글자와 '화면 내 위치(left/center/right)'를 함께 추출한다.

    **구조화된 `"letter": "X"` / `"sign": "X"` 항목만** 인정한다. 과거의 '단독 대문자'
    백업 매치는 프롬프트 안내문이 응답에 echo된 글자(특히 A)를 유령 사인으로 잡아
    로봇을 엉뚱한 방향(-133° 등)으로 보냈다(실측) — 절대 되살리지 말 것.

    위치 단서는 heading 보정에 쓴다: 사인이 화면 가장자리에 보여도 '이 방향'으로
    기록되면 FOV 폭(±30°)만큼 오차가 나므로, left → +20°, right → -20°, center → 0°.
    반환: {letter: heading 보정값(도)}.
    """
    import re

    readings: dict[str, float] = {}
    offsets = (("left", 20.0), ("right", -20.0), ("center", 0.0), ("centre", 0.0), ("middle", 0.0))
    for m in re.finditer(r"[\"']?(?:letter|sign)[\"']?\s*[:=]\s*[\"']([ABCDE])[\"']", text, re.I):
        letter = m.group(1).upper()
        # 같은 JSON 객체({...}) 안의 위치 단어만 본다(±80자 창은 이웃 항목 침범).
        window = _json_item_window(text, m.start(), m.end())
        off = 0.0
        for word, val in offsets:
            if word in window:
                off = val
                break
        readings.setdefault(letter, off)
    return readings


def _circular_mean_deg(angles: list[float]) -> float:
    """각도(도) 리스트의 원형 평균. -180~180 wraparound를 올바르게 처리한다."""
    s = sum(math.sin(math.radians(a)) for a in angles)
    c = sum(math.cos(math.radians(a)) for a in angles)
    return math.degrees(math.atan2(s, c))


async def _turn_to_heading(ctx: Any, target_deg: float, *, tol_deg: float = 12.0, max_steps: int = 8) -> bool:
    """목표 world yaw를 향해 제자리 회전한다(wz>0 = CCW = yaw 증가)."""
    for _ in range(max_steps):
        st = await get_robot_status(ctx)
        err = (target_deg - st.robot.pose.yaw_deg + 180) % 360 - 180
        if abs(err) <= tol_deg:
            return True
        wz = SAFE_TURN_WZ if err > 0 else -SAFE_TURN_WZ
        dur = max(0.4, min(abs(math.radians(err)) / SAFE_TURN_WZ, 1.5))
        await move_velocity(ctx, vx=TURN_VX, wz=wz, duration_s=dur)
    return False


async def _pick_with_retry(ctx: Any) -> dict[str, Any]:
    """pick을 시도하고, 실패하면 원위치 0.3m 반경 안에서 '요리조리' 움직이며 재시도한다.

    사용자 지시: 전진-only fallback은 cube가 옆/뒤로 살짝 어긋난 경우를 못 잡는다 →
    전진·좌·우·대각의 짧은 이동(각 ≈0.3m 이내)을 순서대로 시도하고, pick이 성공하는
    즉시 멈춘다. 이동은 낮은 속도(vy 슬라이드 포함)라 전도 위험이 없다.
    """
    res = result_summary(await pick_nearest_cube(ctx))
    if not res.get("error"):
        return res
    # cube가 1.8m 이상 멀면 0.3m 반경 요리조리로는 못 좁힌다 — 즉시 포기해
    # 호출부(복귀/사이클)가 위치부터 바로잡게 한다(fallback 시간 낭비 컷).
    d_far = _pick_error_distance(res)
    if d_far is not None and d_far > 1.8:
        print(f"  pick 실패(cube까지 {d_far:.1f}m — 요리조리 범위 밖) → 재시도 생략")
        return res
    jiggle = (
        ("전진 0.3m", dict(vx=SAFE_FWD_VX, duration_s=1.6)),
        ("좌로 0.3m", dict(vy=0.15, duration_s=2.0)),
        ("우로 0.6m(원점 기준 우 0.3m)", dict(vy=-0.15, duration_s=4.0)),
        ("좌+전진 대각", dict(vx=SAFE_FWD_VX, vy=0.15, duration_s=1.8)),
    )
    for label, vel in jiggle:
        print(f"  pick 실패({res.get('error')}) → {label} 후 재시도")
        try:
            await move_velocity(ctx, **vel)
        except TimeoutError:
            pass
        res = result_summary(await pick_nearest_cube(ctx))
        if not res.get("error"):
            return res
    return res


# ---------------------------------------------------------------------------
# 구현 helper: 한 바퀴 사인 스캔(heading + 지면거리 좌표 추정) 및 시작 시퀀스
# ---------------------------------------------------------------------------
async def _scan_signs_full_turn(
    ctx: Any, *, api_key: str, stop_on_letter: str | None = None
) -> dict[str, dict[str, Any]]:
    """한 바퀴 회전하며 사인(A~E)의 heading을 VLM '알파벳'만으로 모은다(색상 미사용).

    반환 signs[letter] = {"obs": [(x, y, heading_deg), ...]}
    - heading = 사인이 보인 프레임의 몸통 yaw + 화면 내 위치(left/right) ±20° 보정.

    속도(사용자 지적: 회전-정지-판독 반복이 너무 느림 — 탐색만 수 분):
    **VLM 응답을 기다리지 않고 연속으로 회전**한다(파이프라인). 프레임은 pose와 함께
    태스크로 던져 두고, 완료된 응답만 매 스텝 비차단으로 소비한다 → 스캔 시간이
    '회전 한 바퀴(~15초) + VLM 꼬리'로 준다(기존: 스텝마다 VLM 왕복 대기).
    stop_on_letter가 발견되면 회전을 즉시 멈추고, 이미 던진 프레임의 결과만 거둬
    pad 방향을 공짜로 흡수한다.
    """
    signs: dict[str, dict[str, Any]] = {}
    found_stop = False

    def _consume(reply: str, pose: tuple[float, float, float]) -> None:
        nonlocal found_stop
        for letter, offset_deg in _parse_sign_readings(reply).items():
            entry = signs.setdefault(letter, {"obs": []})
            entry["obs"].append((pose[0], pose[1], pose[2] + offset_deg))
            if stop_on_letter and letter == stop_on_letter:
                found_stop = True

    sem = asyncio.Semaphore(SCAN_VLM_CONCURRENCY)

    async def _ask(jpeg: bytes) -> str:
        async with sem:
            return await asyncio.to_thread(
                ask_vlm, compress_jpeg(jpeg, max_width=640, quality=70),
                _SIGN_SCAN_PROMPT, api_key=api_key,
            )

    pending: list[tuple[asyncio.Task[str], tuple[float, float, float]]] = []
    total_turned_deg = 0.0
    prev_yaw: float | None = None
    try:
        await _retry_async(lambda: set_head(ctx, yaw=0.0, pitch=SCAN_HEAD_PITCH), what="scan set_head")
    except TimeoutError:
        pass

    for step in range(SURVEY_STEPS):
        try:
            status = await _retry_async(lambda: get_robot_status(ctx), what="scan status")
            jpeg = await _retry_async(lambda: get_camera_frame(ctx), what="scan camera")
        except TimeoutError:
            print(f"[Scan] step {step}: 조회 실패 → 이 방향 건너뜀")
        else:
            p = status.robot.pose
            pose = (p.position[0], p.position[1], p.yaw_deg)
            if prev_yaw is not None:
                delta = (pose[2] - prev_yaw + 180) % 360 - 180
                total_turned_deg += abs(delta)
            prev_yaw = pose[2]
            task = asyncio.create_task(_ask(jpeg))
            if stop_on_letter is not None:
                # 첫 A 탐색: '발견 즉시 회전 중단'을 보장하려고 스텝마다 판독을
                # 기다린다. 파이프라인(비대기)은 응답이 오기 전에 한 바퀴를 다
                # 돌아버려 조기 중단이 무력화됐다(실측 — 사용자 지적). 동시 요청도
                # 1이 되어 rate-limit 위험이 없다. 풀턴(survey/lazy)은 아래
                # 파이프라인 유지.
                try:
                    _consume(await task, pose)
                except Exception as exc:
                    print(f"[Scan] VLM 실패({exc})")
            else:
                pending.append((task, pose))

        # 완료된 VLM 결과만 비차단 소비(회전을 멈추지 않는다 — 풀턴 전용).
        still: list[tuple[asyncio.Task[str], tuple[float, float, float]]] = []
        for task, task_pose in pending:
            if task.done():
                try:
                    _consume(task.result(), task_pose)
                except Exception as exc:
                    print(f"[Scan] VLM 실패({exc})")
            else:
                still.append((task, task_pose))
        pending = still
        if found_stop:
            print(f"[Scan] '{stop_on_letter}' 사인 발견 → 회전 즉시 중단(step {step})")
            break
        if total_turned_deg >= SURVEY_MAX_TOTAL_DEG:
            print(f"[Scan] 실측 누적 회전 {total_turned_deg:.0f}° ≥ 한 바퀴 → 회전 종료(step {step})")
            break
        try:
            await _retry_async(
                lambda: move_velocity(
                    ctx, vx=SURVEY_TURN_VX, wz=SURVEY_TURN_WZ, duration_s=SURVEY_TURN_DUR
                ),
                what="scan 회전",
            )
        except TimeoutError:
            print("[Scan] 회전 실패(타임아웃) → 다음 방향")

    # 남은 응답을 거둔다. 단 stop_on_letter로 조기 종료한 경우(첫 A 탐색)는 꼬리를
    # 오래 기다리지 않는다 — 여기서의 pad 방향은 '보너스'일 뿐이고(직후 survey 풀턴이
    # 어차피 다시 채움), VLM이 느리면 이 drain이 수십 초를 먹어 "탐색 끝났는데 go_to가
    # 안 나가는" 정지 구간을 만들었다(실측). 태스크당 최대 2초만 기다리고 버린다.
    for task, task_pose in pending:
        try:
            if found_stop:
                reply = await asyncio.wait_for(task, timeout=2.0)
            else:
                reply = await task
            _consume(reply, task_pose)
        except asyncio.TimeoutError:
            task.cancel()
        except Exception as exc:
            print(f"[Scan] VLM 실패({exc})")
    return signs


def _record_sign_scan(memory: AgentMemory, signs: dict[str, dict[str, Any]], *, overwrite: bool) -> None:
    """스캔 결과를 memory에 기록한다(A는 pad가 아니므로 제외).

    overwrite=True(A 앞에서의 본 스캔)면 기존 기록을 갱신하고, False(스폰 지점 등
    임시 스캔)면 비어 있는 pad만 채운다. 배달 성공으로 확정된 known_pad_positions는
    여기서 건드리지 않는다.
    """
    for letter, entry in signs.items():
        if letter not in _SIGN_LETTER_TO_COLOR:
            continue
        pad_key = f"pad_{letter}"
        obs = entry.get("obs", [])
        if obs and (overwrite or pad_key not in memory.known_pad_rays):
            ox = sum(o[0] for o in obs) / len(obs)
            oy = sum(o[1] for o in obs) / len(obs)
            dir_deg = _circular_mean_deg([o[2] for o in obs])
            memory.known_pad_rays[pad_key] = (ox, oy, dir_deg)


def _mark_a_point(memory: AgentMemory, x: float, y: float, *, set_source: bool = True) -> None:
    """A(컨베이어) 관측점을 누적하고, 선택적으로 복귀 좌표(source_xy)를 갱신한다.

    복귀 좌표는 '처음 pick이 성공한 검증된 지점'으로 **고정**해야 한다(set_source=False
    로 관측점만 누적). pick 재시도의 전진/요리조리 때문에 성공 위치가 매번 벨트 쪽으로
    0.3~0.6m씩 파고드는데, 이를 source로 덮으면 3~4번째 복귀부터 go_to 목표가 컨베이어
    충돌 반경 안으로 들어가 go_to가 움직이지 않는다(실측: "A 즉시 복귀 로그는 떴는데
    로봇이 가만히 서 있음" → pick too far → fallback 낭비).
    """
    if set_source or memory.source_xy is None:
        memory.source_xy = [x, y]
    if all(math.hypot(x - p[0], y - p[1]) > 0.3 for p in memory.a_points):
        memory.a_points.append([x, y])


async def _move_to_open_space(ctx: Any, *, step_m: float = 1.5, tries: int = 4) -> bool:
    """빈 공간으로 이동한다. 전진 후 '실제 이동량'을 재서 막혔으면 방향을 바꾼다.

    A/cube를 전혀 찾지 못했을 때 시야를 바꾸는 최후 수단이다(배달 중 우회는
    목표를 유지하는 _sidestep_toward를 쓴다 — 이 함수가 아니라).
    """
    for _ in range(tries):
        try:
            before = await _retry_async(lambda: get_robot_status(ctx), what="open-space before")
        except TimeoutError:
            return False
        if _is_fallen(before):
            print("[이동] 로봇 fallen 감지 → 이동 포기")
            return False
        bx, by = before.robot.pose.position[0], before.robot.pose.position[1]
        try:
            await move_velocity(ctx, vx=SAFE_FWD_VX, duration_s=max(1.0, step_m / SAFE_FWD_VX))
        except TimeoutError:
            pass
        try:
            after = await _retry_async(lambda: get_robot_status(ctx), what="open-space after")
        except TimeoutError:
            return False
        ax, ay = after.robot.pose.position[0], after.robot.pose.position[1]
        if math.hypot(ax - bx, ay - by) >= step_m * 0.5:
            return True
        # 앞이 막힘: 정면에 장애물을 둔 상태에선 후진이 가장 안전한 이탈이다.
        print("[이동] 앞이 막힘(장애물) → 후진으로 이탈")
        try:
            await move_velocity(ctx, vx=-0.15, duration_s=4.0)
        except TimeoutError:
            pass
        try:
            back = await _retry_async(lambda: get_robot_status(ctx), what="open-space back")
        except TimeoutError:
            return False
        kx, ky = back.robot.pose.position[0], back.robot.pose.position[1]
        if math.hypot(kx - ax, ky - ay) >= 0.3:
            return True
        print("[이동] 후진도 막힘 → 방향 전환")
        try:
            await move_velocity(ctx, vx=TURN_VX, wz=SAFE_TURN_WZ, duration_s=2.5)
        except TimeoutError:
            pass
    return False


# ---------------------------------------------------------------------------
# 구현 helper: no-go zone 회피(밑 뚫린 격자 선반 등 go_to가 못 보는 장애물)
# ---------------------------------------------------------------------------
def _zone_contains(zone: tuple[float, float, float, float], x: float, y: float, margin: float) -> bool:
    x0, y0, x1, y1 = zone
    return (x0 - margin) <= x <= (x1 + margin) and (y0 - margin) <= y <= (y1 + margin)


def _push_out_of_zones(
    zones: list[tuple[float, float, float, float]], x: float, y: float, margin: float
) -> tuple[float, float]:
    """점이 zone 안이면 가장 가까운 변 바깥(+margin)으로 밀어낸다."""
    for zone in zones:
        if not _zone_contains(zone, x, y, margin):
            continue
        x0, y0, x1, y1 = zone
        pad = margin + 0.05
        candidates = [
            (abs(x - (x0 - pad)), x0 - pad, y),
            (abs((x1 + pad) - x), x1 + pad, y),
            (abs(y - (y0 - pad)), x, y0 - pad),
            (abs((y1 + pad) - y), x, y1 + pad),
        ]
        _, x, y = min(candidates)
    return x, y


def _seg_hits_zone(
    zone: tuple[float, float, float, float],
    ax: float, ay: float, bx: float, by: float, margin: float,
) -> bool:
    """선분 a→b가 margin만큼 확장한 zone과 교차하는지(Liang–Barsky clipping)."""
    x0, y0, x1, y1 = zone
    x0 -= margin; y0 -= margin; x1 += margin; y1 += margin
    dx, dy = bx - ax, by - ay
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
        if abs(p) < 1e-12:
            if q < 0:
                return False
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


def _plan_route(
    zones: list[tuple[float, float, float, float]],
    ax: float, ay: float, bx: float, by: float, margin: float,
) -> list[tuple[float, float]]:
    """a→b 직선이 zone에 막히면 모서리 경유 waypoint 목록을 만든다(최대 2개 zone).

    막는 zone의 네 모서리(+여유) 중 '현 위치→모서리'가 그 zone과 다시 교차하지 않고
    총 우회 거리가 최소인 모서리를 고른다. 우회 불가면 빈 목록(go_to에 맡김).
    """
    route: list[tuple[float, float]] = []
    cx, cy = ax, ay
    for _ in range(2):
        hit = next((z for z in zones if _seg_hits_zone(z, cx, cy, bx, by, margin)), None)
        if hit is None:
            return route
        x0, y0, x1, y1 = hit
        m = margin + 0.15
        corners = [(x0 - m, y0 - m), (x0 - m, y1 + m), (x1 + m, y0 - m), (x1 + m, y1 + m)]
        best: tuple[float, tuple[float, float]] | None = None
        for corner in corners:
            # 현 위치와 같은 모서리를 다시 고르면(0거리) 우회가 제자리를 맴돈다 → 제외.
            if math.hypot(corner[0] - cx, corner[1] - cy) < 0.1:
                continue
            if _seg_hits_zone(hit, cx, cy, corner[0], corner[1], margin):
                continue
            detour = math.hypot(corner[0] - cx, corner[1] - cy) + math.hypot(bx - corner[0], by - corner[1])
            if best is None or detour < best[0]:
                best = (detour, corner)
        if best is None:
            return route
        route.append(best[1])
        cx, cy = best[1]
    return route


def _apply_x_limit(
    ry: float, gx: float, gy: float, tgt: list[float] | None
) -> tuple[float, float]:
    """격자 하드 리밋(x ≤ X_MAX_GO_M)을 강제한다.

    목표가 경계를 넘으면 x는 경계(-여유)에 고정하고, 남은 전진은 y로 돌린다 —
    목표 pad의 y 쪽으로 미끄러져(사용자 지시) 경계를 따라 pad에 접근하게 된다.
    """
    lim = X_MAX_GO_M - X_LIMIT_MARGIN_M
    if gx <= lim:
        return gx, gy
    ny = gy
    if tgt is not None and abs(tgt[1] - ry) > 0.15:
        ny = ry + math.copysign(PLACE_PROBE_STEP_M, tgt[1] - ry)
    return lim, ny


async def _fetch_layout_no_go_zones(ctx: Any) -> list[tuple[float, float, float, float]]:
    """scene_layout의 box 장애물을 AABB 목록으로 읽는다(공식 starter와 같은 데이터 소스)."""
    zones: list[tuple[float, float, float, float]] = []
    if not NO_GO_AUTO_FROM_LAYOUT:
        return zones
    try:
        layout = await ctx.state("scene_layout")
    except Exception:
        return zones
    obstacles = layout.get("obstacles", []) if isinstance(layout, dict) else []
    if not isinstance(obstacles, list):
        return zones
    for obs in obstacles:
        if not isinstance(obs, dict) or obs.get("kind") != "box":
            continue
        try:
            x, y = obs["pose"]["position"][:2]
            sx, sy = float(obs["size"][0]), float(obs["size"][1])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if sx * sy > NO_GO_MAX_BOX_AREA_M2:
            continue
        zones.append((float(x) - sx / 2, float(y) - sy / 2, float(x) + sx / 2, float(y) + sy / 2))
    return zones


async def _load_no_go_zones(ctx: Any, memory: AgentMemory) -> None:
    """수동 목록 + scene_layout box를 memory.no_go_zones로 등록하고 좌표를 출력한다.

    출력된 좌표를 보고 격자 선반에 해당하는 항목을 MANUAL_NO_GO_ZONES로 옮겨
    고정할 수 있다(자동 로드가 안 되는 환경 대비).
    """
    memory.no_go_zones = list(MANUAL_NO_GO_ZONES) + await _fetch_layout_no_go_zones(ctx)
    if memory.no_go_zones:
        listed = ", ".join(
            f"({z[0]:.1f},{z[1]:.1f})~({z[2]:.1f},{z[3]:.1f})" for z in memory.no_go_zones
        )
        print(f"[NoGo] 회피 영역 {len(memory.no_go_zones)}개 등록: {listed}")
    else:
        print("[NoGo] 회피 영역 없음 — scene_layout 미제공이면 MANUAL_NO_GO_ZONES에 실측 좌표를 추가하세요")


async def go_to_xy_safe(
    ctx: Any, zones: list[tuple[float, float, float, float]], x: float, y: float,
    *, trusted: bool = False,
) -> Any:
    """no-go zone을 피해 go_to한다. zone이 없으면 go_to_xy와 동일하다.

    1) 목표 x를 격자 하드 리밋 안으로 고정한다(전 이동 공통 백스톱). 기본은 팔
       회전 여유(0.45m)를 뺀 보수적 리밋이지만, trusted=True(이전에 place 성공한
       각인 좌표 등 검증된 지점)면 실제 장애물 경계(X_MAX_GO_M)까지 허용한다 —
       각인 pad가 보수적 리밋 밖(예: x=2.4)이면 직행이 0.2m 앞에서 멈추기 때문.
    2) 목표가 zone 안이면 가장 가까운 바깥 지점으로 조정한다.
    3) 로봇이 zone 안에 있으면(이미 격자 사이로 들어간 경우) 먼저 가장 가까운
       바깥으로 탈출한다.
    4) 직선 경로가 zone과 교차하면 모서리 waypoint를 경유한다.
    """
    x = min(x, X_MAX_GO_M if trusted else X_MAX_GO_M - X_LIMIT_MARGIN_M)
    if not zones:
        return await go_to_xy(ctx, x, y)
    gx, gy = _push_out_of_zones(zones, x, y, NO_GO_MARGIN_M)
    try:
        st = await get_robot_status(ctx)
        rx, ry = st.robot.pose.position[0], st.robot.pose.position[1]
    except Exception:
        return await go_to_xy(ctx, gx, gy)
    ex, ey = _push_out_of_zones(zones, rx, ry, 0.05)
    if (ex, ey) != (rx, ry):
        print(f"  [NoGo] 장애물 영역 안 감지 → 먼저 ({ex:.1f},{ey:.1f})로 탈출")
        try:
            await go_to_xy(ctx, ex, ey)
        except TimeoutError:
            pass
        rx, ry = ex, ey
    for wx, wy in _plan_route(zones, rx, ry, gx, gy, NO_GO_MARGIN_M):
        print(f"  [NoGo] 우회 waypoint ({wx:.1f},{wy:.1f}) 경유")
        try:
            await go_to_xy(ctx, wx, wy)
        except TimeoutError:
            pass
    return await go_to_xy(ctx, gx, gy)


async def ensure_at_source(ctx: Any, memory: AgentMemory) -> None:
    """스폰 위치가 어디든 A(컨베이어) 앞으로 이동해 source_xy를 확정한다.

    사용자 확정 순서(Phase 1→2→3, 절대 pick을 먼저 하지 않는다):
    - Phase 1: setup 도착 즉시 'A 표지판'부터 스캔한다('A' 발견 시 회전 즉시 중단).
      스폰 옆에 우연히 있는 벨트 가운데/뒤쪽 cube를 집는 사고를 원천 차단.
    - Phase 2: 표지판에 '붙을 때까지' 사인을 추적하며 이동만 한다(첫 이동 2.5m 크게,
      이후 1.2m — 매 hop 정면 1프레임으로 방향 보정). 도달 = 이동이 막힘(벨트/표지판
      구조물 앞) 또는 사인을 본 뒤 프레임에서 사라짐(바로 앞이라 시야 위로 벗어남).
    - Phase 3: 그 '표지판 앞' 자리에서만 pick한다. cube가 멀면 이동하지 않고 재시도
      대기 — 벨트가 cube를 표지판 쪽으로 날라다 준다. pick 성공 = A 확정(앞쪽 보장).
    - '현재 위치를 A로 가정' fallback은 폐기(사용자 확정): 확정될 때까지 반복한다
      (startup은 라운드 타이머 전). 예외는 fallen과 VLM key 없음(개발용)뿐.
    - 유령 사인 방지: 전용 JSON 프롬프트(_SIGN_SCAN_PROMPT) + 구조화 항목만 인정하는
      파서(과거 안내문의 'A' echo가 -133° 유령 방향을 만들던 원인 제거).
    """
    api_key = _tokamak_key()
    have_vlm = bool(api_key) and not api_key.startswith("tok_your")

    async def _confirm_here(reason: str) -> None:
        st = await _retry_async(lambda: get_robot_status(ctx), what="source pose")
        _mark_a_point(memory, st.robot.pose.position[0], st.robot.pose.position[1])
        # 이 순간의 heading = cube를 바라보는 방향. 복귀 후 이 방향으로 돌려세운다.
        memory.source_heading_deg = st.robot.pose.yaw_deg
        print(f"[Source] A 확정({reason}): ({memory.source_xy[0]:.2f},{memory.source_xy[1]:.2f})"
              f" heading={memory.source_heading_deg:.0f}°")

    if not have_vlm:
        # 탐색 수단(알파벳 VLM)이 아예 없는 유일한 예외 — 현재 위치를 가정할 수밖에 없다.
        print("[Source] VLM key 없음 — A 사인 탐색 불가 → 현재 위치 가정(개발/디버그 전용)")
        try:
            st = await get_robot_status(ctx)
            _mark_a_point(memory, st.robot.pose.position[0], st.robot.pose.position[1])
        except Exception:
            pass
        return

    # ── 사용자 확정 순서를 1:1로 구현한다 ──────────────────────────────────
    #  Phase 1: setup 도착 즉시 'A 표지판'부터 스캔한다(절대 pick 먼저 하지 않음 —
    #           스폰 옆에 우연히 있는 벨트 가운데/뒤쪽 cube를 집는 사고 방지).
    #  Phase 2: 표지판에 '붙을 때까지' 사인을 추적하며 이동만 한다. 도달 판정 =
    #           이동이 막힘(벨트/표지판 구조물 앞) 또는 (사인을 본 뒤) 사인이
    #           프레임에서 사라짐(바로 앞이라 시야 위로 벗어남).
    #  Phase 3: 그 '표지판 앞' 자리에서만 pick한다. cube가 아직 멀면 이동하지 않고
    #           재시도하며 기다린다 — 벨트가 cube를 앞(표지판 쪽)으로 날라다 준다.
    # (빠른 경로) 기본 스폰은 A 표지판 바로 앞이다(setup 미사용 시 — 사용자 확정:
    # 그땐 탐색 없이 바로 pick). 즉시 pick을 1회 시도한다:
    #  - 성공 + 정면에 'A' 사인 → 그 자리가 A-front, 즉시 확정(탐색 0초).
    #  - 성공했지만 사인 미확인(벨트 중간일 수 있음) → cube는 든 채로 Phase1~2로
    #    표지판까지 가서 '그 도달 지점'을 source로 확정한다(Phase3 pick은 생략).
    #  - 실패(too far — 랜덤 스폰) → 자연히 Phase1 탐색으로 넘어간다.
    already_holding = False
    res0 = result_summary(await pick_nearest_cube(ctx))
    if not res0.get("error"):
        if await _front_sign_dir(ctx, "A") is not None:
            await _confirm_here("스폰 즉시 pick·A 사인 확인")
            return
        already_holding = True
        print("[Source] 즉시 pick 성공(사인 미확인) — 표지판 위치만 확정하러 이동")

    blank_scans = 0   # 사인을 하나도 못 읽은 연속 스캔 횟수(VLM 일시 실패 감지)
    while True:   # 확정될 때까지 반복(사용자 확정: '현재 위치 가정' 폐기).
        # fallen이면 이동/pick이 불가 → 유일한 중단 사유.
        try:
            st0 = await _retry_async(lambda: get_robot_status(ctx), what="source fallen check")
        except TimeoutError:
            st0 = None
        if st0 is not None and _is_fallen(st0):
            _mark_a_point(memory, st0.robot.pose.position[0], st0.robot.pose.position[1])
            print("[Source] robot fallen → 현재 위치를 A로 두고 종료(회복 불가)")
            return

        # ── Phase 1: A 표지판 스캔(발견 즉시 회전 중단 — 스텝 동기 판독) ──
        signs = await _scan_signs_full_turn(ctx, api_key=api_key, stop_on_letter="A")
        _record_sign_scan(memory, signs, overwrite=False)   # B~E pad 방향 공짜 기록
        a_entry = signs.get("A")
        if not (a_entry and a_entry.get("obs")):
            # A 미발견 처리(사용자 지적: 무조건 '열린 공간 이동'은 벽 구석에서
            # 전진 막힘→후진 헛동작을 만들었다):
            #  ① 다른 사인이라도 봤으면 그 방향(사인들이 있는 개활지 쪽)으로 2m 이동.
            #  ② 아무 사인도 못 봤으면(VLM 일시 실패 가능) 제자리 재스캔 1회.
            #  ③ 2연속 전무일 때만 최후 수단으로 열린 공간 이동.
            other = next((e for e in signs.values() if e.get("obs")), None)
            if other is not None:
                od = _circular_mean_deg([o[2] for o in other["obs"]])
                print(f"[Source] A 미발견 — 다른 사인 방향({od:.0f}°)으로 2m 이동 후 재스캔")
                blank_scans = 0
                try:
                    st = await get_robot_status(ctx)
                    rx, ry = st.robot.pose.position[0], st.robot.pose.position[1]
                    rad = math.radians(od)
                    await go_to_xy_safe(
                        ctx, memory.no_go_zones,
                        rx + 2.0 * math.cos(rad), ry + 2.0 * math.sin(rad),
                    )
                except TimeoutError:
                    pass
            elif blank_scans == 0:
                blank_scans = 1
                print("[Source] 사인 전무(판독 일시 실패 가능) → 제자리 즉시 재스캔")
            else:
                blank_scans = 0
                print("[Source] 사인 전무 2연속 → 열린 공간으로 이동 후 재스캔")
                await _move_to_open_space(ctx)
            continue
        blank_scans = 0
        a_dir = _circular_mean_deg([o[2] for o in a_entry["obs"]])
        print(f"[Source] Phase1: A 표지판 방향 {a_dir:.0f}° → 표지판에 붙으러 이동")

        # ── Phase 2: 표지판 '정면'에 붙기 — 도달 판정은 사인 기반만(사용자/GPT 확정) ──
        #  '이동 막힘 = 도달'은 오판이었다: 접근 경로가 벨트 '중간 옆면'에 부딪혀도
        #  도달로 처리돼 중간 cube를 집었다(실측 — 벨트 순환 정지). 이제 도달은
        #    ① 사인이 center에 보이는 상태에서 더 못 감(= 표지판 정면에 붙음)
        #    ② 사인을 본 직후 프레임에서 소실(= 바로 앞이라 시야 위로 벗어남)
        #  뿐이다. 표지판 정면이 아닌 곳에서 막히면 사인 방향 기준 횡이동으로 옆면을
        #  돌아 계속 접근한다.
        seen_sign = False
        last_off: float | None = None   # 마지막 사인 판독의 화면 offset(0=center)
        arrived = False
        for hop in range(10):
            # 매 hop 판독(스캔이 방금 A를 본 heading 그대로라 첫 판독도 거의 성공).
            use_goto = True
            step = 2.5
            reading = await _front_sign_reading(ctx, "A")
            if reading is not None:
                a_dir, last_off, size = reading   # 사인이 보이는 동안 실시간 보정
                seen_sign = True
                if abs(last_off) >= 1.0:
                    # 사인이 left/right → 이동 없이 회전만으로 center 정렬 후 재확인.
                    print(f"[Source] Phase2: 사인이 측면(offset {last_off:+.0f}°) → 회전 정렬")
                    await _turn_to_heading(ctx, a_dir, tol_deg=8.0)
                    continue
                if size == "large":
                    # center + 충분히 큼 = 표지판 바로 앞(A_front_ready).
                    arrived = True
                    print("[Source] Phase2: 사인 center+대형 = A-front 도달")
                    break
                # center인데 작음/중간 = 정면에 표지판이 확인된 직선 경로 →
                # go_to 대신 '직진'으로 붙는다(go_to는 가까운 목표가 벨트 너머에
                # 찍히면 뒤로 삥 돌아간다 — 실측: "살짝 앞이면 되는데 뒤쪽으로").
                use_goto = False
                step = 1.2 if size == "medium" else 2.0
            elif seen_sign:
                arrived = True
                print("[Source] Phase2: 사인이 시야에서 벗어남 = 표지판 바로 앞 → 도달")
                break
            try:
                st = await get_robot_status(ctx)
                hx0, hy0 = st.robot.pose.position[0], st.robot.pose.position[1]
                mode = "go_to" if use_goto else "직진"
                print(f"[Source] Phase2: 표지판 방향 {a_dir:.0f}°로 {step:.1f}m {mode} 접근({hop + 1}/10)")
                if use_goto:
                    rad = math.radians(a_dir)
                    await go_to_xy_safe(
                        ctx, memory.no_go_zones,
                        hx0 + step * math.cos(rad), hy0 + step * math.sin(rad),
                    )
                    await _turn_to_heading(ctx, a_dir)
                else:
                    # 이미 center 정렬 상태 — 정면 직진(회피 불필요, 표지판이 정면).
                    await move_velocity(ctx, vx=SAFE_FWD_VX, duration_s=step / SAFE_FWD_VX)
                st2 = await get_robot_status(ctx)
                moved = math.hypot(
                    st2.robot.pose.position[0] - hx0, st2.robot.pose.position[1] - hy0
                )
            except TimeoutError:
                moved = 0.0
            if moved < 0.35:
                if seen_sign and last_off is not None and abs(last_off) < 1.0:
                    arrived = True
                    print("[Source] Phase2: 표지판 정면(center)에서 막힘 = A-front 도달")
                    break
                # 표지판 정면이 아닌데 막힘 = 벨트 옆면 등 → 횡이동으로 우회 후 계속.
                print("[Source] Phase2: 막힘(표지판 정면 아님) → 횡이동으로 옆면 우회")
                if not await _sidestep_toward(ctx, memory, a_dir):
                    print("[Source] Phase2: 우회도 막힘 → 처음부터 재탐색")
                    break
        if not arrived:
            print("[Source] Phase2: 표지판 정면 도달 실패 → 재탐색")
            continue

        # ── Phase 3: 표지판 앞에서 pick ──
        if already_holding:
            # 스폰 즉시 pick으로 cube는 이미 들었다 — 표지판 앞 도달 지점만 확정.
            await _confirm_here("표지판 앞 도달(cube는 스폰 직후 확보)")
            return
        for wait_i in range(8):
            res = result_summary(await pick_nearest_cube(ctx))
            if not res.get("error"):
                await _confirm_here("표지판 앞 pick 성공(cube 확보)")
                return
            d_cube = _pick_error_distance(res)
            d_txt = f"{d_cube:.2f}m" if d_cube is not None else "미출현"
            print(f"[Source] Phase3: 표지판 앞 — cube {d_txt} ({wait_i + 1}/8)")
            if d_cube is not None and 1.2 < d_cube <= 2.2:
                # 표지판 앞인데 cube가 살짝 멂(pick 1.2m 규칙은 시뮬레이터 고정) —
                # 대기만 하지 말고 정면 직진으로 (d-1.0)m 붙어서 즉시 재시도.
                try:
                    await move_velocity(
                        ctx, vx=SAFE_FWD_VX, duration_s=max(0.6, (d_cube - 1.0) / SAFE_FWD_VX)
                    )
                except TimeoutError:
                    pass
                continue
            if wait_i == 3:
                # 중간에 한 번 요리조리(표지판 앞 미세 어긋남 흡수 — 0.3m 반경).
                res = await _pick_with_retry(ctx)
                if not res.get("error"):
                    await _confirm_here("표지판 앞 pick 성공(요리조리)")
                    return
            await asyncio.sleep(1.2)
        print("[Source] Phase3: 표지판 앞에서 cube 미확보 → 처음부터 재탐색")


async def survey_pads(ctx: Any, memory: AgentMemory) -> None:
    """A 앞에서 한 바퀴 돌며 4개 pad의 방향과 지면거리 추정 좌표를 기록한다.

    A 중심으로 B/C/D/E가 동서남북에 있고 A에서 사인이 모두 보이므로(맵 특성),
    이 한 번의 스캔으로 4방향을 다 얻는 것이 목표다. 못 잡은 pad는 배달할 때
    find_pad_direction으로 필요할 때만(lazy) 찾는다.
    """
    api_key = _tokamak_key()
    if not api_key or api_key.startswith("tok_your"):
        print("[Survey] VLM key 없음 → pad survey 건너뜀(배달 시 lazy 탐색)")
        return

    print("[Survey] A 앞에서 한 바퀴: pad 사인 방향(알파벳) 기록...")
    signs = await _scan_signs_full_turn(ctx, api_key=api_key)
    _record_sign_scan(memory, signs, overwrite=True)

    all_pads = ["pad_B", "pad_C", "pad_D", "pad_E"]
    missing = [pk for pk in all_pads if pk not in memory.known_pad_rays]
    dirs_txt = {
        pk: f"{v[2]:.0f}°" for pk, v in sorted(memory.known_pad_rays.items())
    }
    print(
        f"[Survey] 완료. 방향: {dirs_txt}"
        + (f" / 미발견(lazy): {missing}" if missing else "")
    )
    try:
        await _retry_async(lambda: set_head(ctx, yaw=0.0, pitch=0.15), what="survey set_head")
    except TimeoutError:
        pass


async def find_pad_direction(ctx: Any, memory: AgentMemory, pad_key: str, *, max_moves: int = 3) -> bool:
    """방향을 모르는 pad를 그 자리서 회전+VLM으로 찾는다(lazy discovery).

    한 바퀴 돌아도 안 보이면(가림) 열린 공간으로 이동해 시야를 바꿔 재시도한다.
    """
    api_key = _tokamak_key()
    if not api_key or api_key.startswith("tok_your"):
        return False
    letter = pad_key.split("_")[-1]
    print(f"[Lazy] {pad_key}(사인 {letter}) 방향 탐색 시작...")
    for move in range(1, max_moves + 1):
        signs = await _scan_signs_full_turn(ctx, api_key=api_key)
        _record_sign_scan(memory, signs, overwrite=False)
        if pad_key in memory.known_pad_rays:
            print(f"[Lazy] {pad_key} 방향 확보")
            return True
        print(f"[Lazy] {pad_key} 못 찾음 → 열린 공간으로 이동 후 재시도({move}/{max_moves})")
        await _move_to_open_space(ctx)
    print(f"[Lazy] {pad_key} 방향 탐색 실패")
    return False


async def _return_home_and_quick_pick(ctx: Any, memory: AgentMemory) -> dict[str, Any] | None:
    """A(컨베이어) 좌표로 복귀해 바로 pick_entity로 집는다(사용자 확정: 색 추종 없이).

    배달 직후·드롭 직후 등 '빈손으로 A에서 떨어진' 모든 상황의 공통 복귀 경로.
    A는 배달 성공/pick 성공으로 확정된 좌표(source_xy)라 go_to로 정확히 돌아가면
    컨베이어 cube가 pick 반경 안에 있다 → 바로 pick, 실패 시 _pick_with_retry가 반
    걸음 전진 후 1회 재시도한다. 그래도 안 되면 아직 cube가 안 나온 것 → None.
    """
    if not memory.source_xy:
        return None
    try:
        st = await get_robot_status(ctx)
        if _is_fallen(st):
            print("  → A 복귀 생략(robot fallen)")
            return None
    except Exception:
        pass
    hx, hy = memory.source_xy
    print(f"  → A 즉시 복귀: ({hx:.1f},{hy:.1f})")
    try:
        await _retry_async(
            lambda: go_to_xy_safe(ctx, memory.no_go_zones, hx, hy), what="A 복귀 go_to", retries=1
        )
    except CompletionTimeout:
        raise
    except Exception:
        print("  → A 복귀 go_to 실패 — 다음 cycle에서 재시도")
        return None
    try:
        # 도착 검증: go_to가 목표 근처에 실제로 도달했는지 확인한다. 목표가 장애물에
        # 물려 있거나 경로 계획이 실패하면 로봇이 제자리에 남는다(실측) — 그때는
        # A 확정 heading의 '반대쪽으로 0.5m 물린' 지점으로 1회 재시도한다.
        st = await get_robot_status(ctx)
        rx, ry = st.robot.pose.position[0], st.robot.pose.position[1]
        if math.hypot(rx - hx, ry - hy) > 1.5:
            print(f"  → 복귀 미도달(목표까지 {math.hypot(rx - hx, ry - hy):.1f}m) → 0.5m 물린 지점 재시도")
            bx, by = hx, hy
            if memory.source_heading_deg is not None:
                rad = math.radians(memory.source_heading_deg)
                bx, by = hx - 0.5 * math.cos(rad), hy - 0.5 * math.sin(rad)
            await go_to_xy_safe(ctx, memory.no_go_zones, bx, by)
            st = await get_robot_status(ctx)
            rx, ry = st.robot.pose.position[0], st.robot.pose.position[1]
            if math.hypot(rx - hx, ry - hy) > 1.8:
                print("  → 복귀 재시도도 미도달 — 다음 cycle에서 재시도")
                return None
        # 복귀 go_to의 도착 heading은 임의다 — cube가 등 뒤에 있으면 pick 재시도
        # 전진이 반대쪽으로 가며 계속 실패한다(실측: "A 근처에서 pick 실패 반복").
        # A 확정 때 저장한 heading으로 돌려세워 컨베이어를 정면에 둔다.
        if memory.source_heading_deg is not None:
            await _turn_to_heading(ctx, memory.source_heading_deg)
        # A 좌표에 도착했으니 바로 pick(색 추종 없이). 성공하면 새 cube 확보.
        print("  → A 복귀 완료 → 즉시 pick 시도")
        res = await _pick_with_retry(ctx)
        if res.get("error"):
            print(f"  → 복귀 즉시 pick 실패({res.get('error')}) — cube 아직 없음/멂, 다음 cycle 대기")
            return None
        return res
    except CompletionTimeout:
        raise
    except Exception as exc:
        print(f"  → 복귀 즉시 pick 실패({exc})")
    return None


# ---------------------------------------------------------------------------
# 구현 helper: 배달(navigate_to_pad) — 목표 pad를 성공/명시적 실패까지 유지
# ---------------------------------------------------------------------------
async def _sidestep_toward(ctx: Any, memory: AgentMemory, dir_deg: float) -> bool:
    """직진이 막혔을 때 pad 방향(dir_deg) 기준 좌/우 90°로 비켜선다.

    후진·180° 회전과 달리 pad와의 거리를 유지한 채 경로만 바꾸는 우회다.
    좌/우는 교대로 시도해 같은 쪽 장애물에 반복해서 막히지 않게 한다.
    """
    try:
        st = await _retry_async(lambda: get_robot_status(ctx), what="sidestep pose")
    except TimeoutError:
        return False
    if _is_fallen(st):
        return False
    rx, ry = st.robot.pose.position[0], st.robot.pose.position[1]
    side = memory.detour_side
    memory.detour_side = -side   # 다음 우회는 반대쪽
    perp = math.radians(dir_deg + 90.0 * side)
    tx = rx + DETOUR_SIDE_M * math.cos(perp)
    ty = ry + DETOUR_SIDE_M * math.sin(perp)
    print(f"  우회: pad 방향 기준 {'좌' if side > 0 else '우'}로 {DETOUR_SIDE_M}m 비켜서기 → ({tx:.1f},{ty:.1f})")
    try:
        await go_to_xy_safe(ctx, memory.no_go_zones, tx, ty)
    except TimeoutError:
        pass
    try:
        after = await _retry_async(lambda: get_robot_status(ctx), what="sidestep after")
    except TimeoutError:
        return False
    ax, ay = after.robot.pose.position[0], after.robot.pose.position[1]
    return math.hypot(ax - rx, ay - ry) >= DETOUR_SIDE_M * 0.4


def _place_gate(memory: AgentMemory, pad_key: str, rx: float, ry: float) -> tuple[bool, str]:
    """place 시도를 허용할 위치인지 판정한다(좌표 기반, 색상 미사용).

    '도착 판정' 자체는 place_entity의 pallet 1.2m 판정이 담당한다(에러 메시지로 확인된
    시뮬레이터 규칙). 이 게이트는 place가 '성공해 버리면 안 되는' 두 위험만 거른다:
      (a) A(pad_A/컨베이어) 근처 — 여기서 place가 성공하면 컨베이어가 cube를 회수해
          가짜 성공이 된다 → A에서 MIN_PLACE_DIST_M 밖에서만 허용.
      (b) 목표가 아닌 pad의 알려진 좌표가 코앞이고 목표 pad보다 가까움 — 잘못된 pad
          배달은 분류 벤치마크가 즉시 종료된다(Workshop 1) → 금지.
    카메라/색상은 전혀 보지 않는다(사용자 확정: pick 후 색상 완전 배제).
    """
    dist_a = _dist_to_a(memory, rx, ry)
    if dist_a < MIN_PLACE_DIST_M:
        return False, f"A에서 {dist_a:.1f}m — 너무 가까움"

    tgt = memory.known_pad_positions.get(pad_key) or memory.pad_estimates.get(pad_key)
    d_tgt = math.hypot(tgt[0] - rx, tgt[1] - ry) if tgt else None
    coords: dict[str, list[float]] = {}
    coords.update(memory.pad_estimates)
    coords.update(memory.known_pad_positions)   # 확정 좌표가 추정보다 우선
    for other, xy in coords.items():
        if other == pad_key:
            continue
        d = math.hypot(xy[0] - rx, xy[1] - ry)
        if d < WRONG_PAD_GUARD_M and (d_tgt is None or d < d_tgt):
            return False, f"{other} 좌표에서 {d:.1f}m — 오배달 위험"
    return True, f"A거리 {dist_a:.1f}m"


async def _place_and_verify(ctx: Any, memory: AgentMemory, pad_key: str) -> str:
    """place를 실행하고 판정한다: delivered | not_placed (사용자 확정 단순화).

    성공 신호 = place 스킬 자체가 성공(error 없음) 또는 cube가 손에서 빠짐.
    delivered '카운트'는 시뮬레이터 반영 지연 때문에 판정에 쓰지 않는다 — 폴링을
    넣어도 화면상 성공을 '놓쳤다'로 오판하는 재발이 있었고(실측 2회), 그 오탐이
    각인 실패·복귀 생략을 일으켰다. cube가 놓일 수 있는 곳은 pallet(A~E)뿐이고
    A/타 pad는 게이트가 사전 차단하므로 '빠짐 = 목표 pad 배달'로 확정한다(사용자
    확정: 오배달이면 어차피 벤치마크가 즉시 끝나 구분의 실익도 없다).
    """
    res = result_summary(await place_nearest_zone(ctx))
    placed = not res.get("error")
    if not placed:
        # 스킬이 에러를 줬어도 cube가 손에서 빠졌으면 놓인 것(detach는 즉시 반영).
        placed = (await get_held_cube_info(ctx)) is None
    if placed:
        try:
            st = await get_robot_status(ctx)
            rx, ry = st.robot.pose.position[0], st.robot.pose.position[1]
            # 자가갱신(사용자 확정): '첫' 성공 좌표만 각인하고 이후 고정.
            if pad_key not in memory.known_pad_positions:
                memory.known_pad_positions[pad_key] = [rx, ry]
                print(f"  → 배달 성공 ✅ ({pad_key} 좌표 각인: {rx:.1f},{ry:.1f} — 이후 고정)")
            else:
                print(f"  → 배달 성공 ✅ ({pad_key} 각인 좌표 유지)")
        except Exception:
            print(f"  → 배달 성공 ✅ ({pad_key})")
        return "delivered"
    print(f"  → place 실패(cube 유지): {res.get('error')}")
    return "not_placed"


async def deliver_held_cube(ctx: Any, memory: AgentMemory, color: str) -> dict[str, Any]:
    """든 cube를 색에 맞는 pad로 배달한다 — 성공/명시적 실패까지 목표를 잃지 않는다.

    Level 1 원칙(사용자 확정): pick 후에는 색상 인식을 아예 쓰지 않는다. 목표 pad는
    코드 매핑(색→pad_key)으로 이미 정해져 있고, 이동은 전부 go_to(장애물 회피),
    '도착 판정'은 place_entity 자체의 pallet 1.2m 판정을 센서로 쓴다:
      1) 목표 좌표로 go_to 한 번(대이동): 확정 좌표(이전 배달 성공한 로봇 위치, 그대로
         감) > survey 추정 좌표(pallet일 수 있어 1.0m 앞 지점) > 사인 방향 ray(방향만).
         셋 다 없으면 그 자리서 lazy 스캔으로 먼저 찾는다.
      2) place 프로브: 게이트(A/타 pad 거리) 통과 시 place 시도 → 실패("not near a
         pallet")면 pad 방향으로 0.7m씩 go_to 전진 후 재시도. 성공 창이 1.2m 반경
         (지름 2.4m)이므로 0.7m 스텝은 창을 절대 건너뛰지 않는다.
      3) 막힘 감지: go_to가 끝났는데 실제 이동량이 거의 0이면 — 선반처럼 밑이 뚫려
         go_to가 '열린 길'로 착각하는 장애물(실측 확인) — 좌/우 횡이동 후 같은 목표를
         재시도한다. 후진/180° 회전으로 pad에서 멀어지는 동작은 없다.
      4) 성공하면 그 로봇 위치를 pad 좌표로 갱신(odometry 자가 갱신, 매 배달마다
         최신화) 후 살짝 후진하고 A로 복귀해 다음 cube를 바로 집는다.
    """
    pad_key = _pad_key_for_color(color)
    if not pad_key:
        return {"action": "navigate_to_pad", "status": "failed", "reason": f"매칭 pad 없음({color})"}
    out: dict[str, Any] = {"action": "navigate_to_pad", "target_color": color, "placed": False}

    async def _finish_success() -> None:
        # place 직후 pad에 딱 붙은 채 걸으면 모서리에 걸려 넘어진다(실측) →
        # ≈0.3m 후진으로 거리를 확보한 뒤 A로 복귀해 다음 cube를 바로 집는다.
        try:
            await move_velocity(ctx, vx=-0.15, duration_s=2.0)
        except TimeoutError:
            pass
        quick = await _return_home_and_quick_pick(ctx, memory)
        if quick:
            out["auto_pick"] = quick

    # --- 목표 정보 수집(전부 좌표/방향 — 색상은 여기서부터 일절 사용하지 않는다) ---
    # exact(배달 성공으로 확정된 좌표)가 있으면 탐색은 완전히 생략된다(자가 갱신:
    # 성공할 때마다 최신 위치로 덮어씀 — 사용자 요구 4). 없을 때만 방향(ray)을 쓰고,
    # 방향조차 없으면 그때만 lazy 스캔으로 찾는다.
    exact = memory.known_pad_positions.get(pad_key)
    ray = memory.known_pad_rays.get(pad_key)
    if exact is None and ray is None:
        await find_pad_direction(ctx, memory, pad_key)
        ray = memory.known_pad_rays.get(pad_key)
        if ray is None:
            out["reason"] = "pad 위치/방향을 찾지 못함 — 다음 cycle 재시도"
            return out

    try:
        st = await _retry_async(lambda: get_robot_status(ctx), what="deliver pose")
    except TimeoutError:
        return out
    rx, ry = st.robot.pose.position[0], st.robot.pose.position[1]

    # 출발 여유(사용자 지적): pick pose는 벨트에 붙어 있어, 그 상태로 배달 go_to를
    # 쏘면 경로가 벨트를 스치며 0.03m 막힘/전도가 났다(실측). A 근처에서 출발하면
    # 0.4m 후진해 벨트와 거리를 확보한 뒤 경로를 잡는다(place 후 후진과 같은 원리).
    if _dist_to_a(memory, rx, ry) < 1.5:
        try:
            await move_velocity(ctx, vx=-0.15, duration_s=2.6)   # ≈0.4m 후진
            st = await get_robot_status(ctx)
            rx, ry = st.robot.pose.position[0], st.robot.pose.position[1]
        except TimeoutError:
            pass

    # ── 각인 좌표 직행(사용자 확정): pad 좌표를 이미 알면 중간 경유점·프로브 탐색을
    # 전부 건너뛰고 go_to 한 번으로 그 좌표(=이전에 place 성공한 pad 앞)로 직행해
    # place한다. 로봇이 어디에 있든 한 방에 pad 앞으로 간다. place가 살짝 못 미치면
    # 좌표 쪽으로 소폭 직진하며 3회까지 재시도하고, 그래도 실패면 좌표가 낡은 것이니
    # 폐기하고 이번 시도를 끝낸다(다음 cycle이 ray로 새로 찾는다).
    if exact is not None:
        gx, gy = exact[0], exact[1]
        print(f"  배달({pad_key}): 각인 좌표 직행(via=exact) → ({gx:.1f},{gy:.1f})")
        try:
            await go_to_xy_safe(ctx, memory.no_go_zones, gx, gy, trusted=True)
        except CompletionTimeout:
            raise
        except TimeoutError:
            pass
        for _ in range(3):
            if _is_fallen(await get_robot_status(ctx)):
                print(f"  배달({pad_key}): 로봇 fallen → 배달 중단")
                out["fallen"] = True
                return out
            outcome = await _place_and_verify(ctx, memory, pad_key)
            if outcome == "delivered":
                out.update({"placed": True, "via": "exact"})
                await _finish_success()
                return out
            # 살짝 못 미침 → 각인 좌표 쪽으로 정렬 후 소폭 직진(회피 불필요, 코앞).
            try:
                st = await get_robot_status(ctx)
                rx2, ry2 = st.robot.pose.position[0], st.robot.pose.position[1]
                aim = math.degrees(math.atan2(exact[1] - ry2, exact[0] - rx2))
                await _turn_to_heading(ctx, aim, tol_deg=12.0)
                await move_velocity(ctx, vx=SAFE_FWD_VX, duration_s=1.0)   # ≈0.25m
            except TimeoutError:
                pass
        memory.known_pad_positions.pop(pad_key, None)
        print(f"  배달({pad_key}): 각인 좌표 직행 실패 → 좌표 폐기(다음 cycle 재탐색)")
        out["via"] = "exact"
        return out

    # --- 초기 go_to 목표(대이동 한 번) + 전진 방향 (여기부터 ray 경로 전용) ---
    # 방향만 앎(첫 배달): 사인 방향으로 '고정 방향 전진 + place 프로브'가 전부다.
    # 과거의 '임시 추정 좌표(target)' 방식은 추정 거리가 place 금지 반경(A 1.8m)
    # 안에 떨어지면 게이트 불통 + 지나침-금지 클램프가 전진을 5cm로 묶어 로봇이
    # 그 자리에 갇혔다(실측: "게이트 불통(A에서 0.8m) → 전진 계속"인데 정지).
    # → target 없이 고정 방향 전진으로 바꾸고, 시작점을 게이트 밖(2.5m)에 둔다.
    # 안전망은 A-이탈 상한(4.5m)·x리밋·프로브 한도·사인 방향 재확인이 담당한다.
    target: list[float] | None = None
    _, _, last_dir = ray
    rad = math.radians(last_dir)
    first = MIN_PLACE_DIST_M + PLACE_PROBE_STEP_M   # A 가드 바로 밖에서 첫 place
    gx, gy = rx + first * math.cos(rad), ry + first * math.sin(rad)
    via = "ray"
    gx, gy = _apply_x_limit(ry, gx, gy, target)
    # ray 목표가 A/타 pad 구조물 '위'에 찍히면 go_to가 관통 경로를 만들어 구조물을
    # 밀고 나간다(실측: C가 A 건너편 → 목표가 A 한가운데) → 반경 밖으로 민다.
    gx, gy = _push_goal_outside_landmarks(memory, gx, gy, exclude_pad=pad_key)
    print(f"  배달({pad_key}): via={via} 초기 목표 ({gx:.1f},{gy:.1f}) 방향 {last_dir:.0f}°")

    # A(컨베이어) 구조물을 반대쪽으로 크게 돌아가는 비효율 방지(사용자 지적: C로 갈 때
    # A를 뒤돌아 감): A 근처에서 출발하면 'A 중심에서 pad 방향으로 비켜난 지점'을 먼저
    # 경유해 pad 쪽 면으로 빠져나간다 → go_to가 최단쪽 경로를 잡는다.
    if memory.a_points:
        acx = sum(p[0] for p in memory.a_points) / len(memory.a_points)
        acy = sum(p[1] for p in memory.a_points) / len(memory.a_points)
        if math.hypot(rx - acx, ry - acy) < 2.0:
            if target is not None:
                hx_, hy_ = target[0] - acx, target[1] - acy
            else:
                hx_, hy_ = math.cos(math.radians(last_dir)), math.sin(math.radians(last_dir))
            norm = math.hypot(hx_, hy_) or 1.0
            wpx = acx + A_EXIT_WAYPOINT_M * hx_ / norm
            wpy = acy + A_EXIT_WAYPOINT_M * hy_ / norm
            wpx, wpy = _apply_x_limit(ry, wpx, wpy, target)
            wpx, wpy = _push_goal_outside_landmarks(memory, wpx, wpy, exclude_pad=pad_key)
            print(f"  배달({pad_key}): A 이탈 경유점 ({wpx:.1f},{wpy:.1f}) — pad 쪽 면으로 출발")
            try:
                await go_to_xy_safe(ctx, memory.no_go_zones, wpx, wpy)
            except CompletionTimeout:
                raise
            except TimeoutError:
                pass
            try:
                st = await get_robot_status(ctx)
                rx, ry = st.robot.pose.position[0], st.robot.pose.position[1]
            except Exception:
                pass

    # ── 여기부터 ray 프로브 루프(exact는 위에서 직행·early-return) ──
    # 철학(사용자 확정): "완벽한 인식 후 place"가 아니라 "빠르게 근처까지 가고
    # place를 싼 도착-검증 센서로 적극 사용". 비싼 검증(VLM/360°)은 실패가 반복될
    # 때만. 게이트는 좌표 기반(A 1.8m + 타 pad 오배달 가드)만 — 비용 0.
    bad_dir = False            # A-이탈 등 '방향 자체가 틀림' 확정 신호(ray 갱신 금지)
    skip_goto = False          # 직전에 raw 직진으로 이동했으면 이번 go_to는 생략
    prev_d_a = float("inf")    # 직전 프로브의 A거리(진전 없음 감지용)
    d_a_stall = 0              # A거리가 정체된 연속 프로브 수
    stalls = 0                 # go_to 이동량이 거의 없는 연속 프로브 수(정지 감지)
    for probe in range(PLACE_PROBE_MAX_STEPS):
        # go_to 실행 + '실제 이동량' 검사. 선반처럼 밑이 뚫린 장애물은 go_to가
        # 열린 길로 착각해 제자리걸음한다(실측 확인) → 이동량으로만 막힘을 판정한다.
        bx, by = rx, ry
        if skip_goto:
            skip_goto = False   # 코앞 raw 직진 직후 — go_to를 태우면 뺑 돌 수 있다.
        else:
            try:
                await go_to_xy_safe(ctx, memory.no_go_zones, gx, gy)
            except CompletionTimeout:
                raise
            except TimeoutError:
                print(f"  배달({pad_key}): go_to 타임아웃 → 이동량으로 막힘 판정")
        try:
            st = await _retry_async(lambda: get_robot_status(ctx), what="deliver step pose")
        except TimeoutError:
            break
        if _is_fallen(st):
            print(f"  배달({pad_key}): 로봇 fallen → 배달 중단")
            out["fallen"] = True
            return out
        rx, ry = st.robot.pose.position[0], st.robot.pose.position[1]
        moved = math.hypot(rx - bx, ry - by)

        # 하드 상한: A에서 너무 멀어졌다 = 목표 방향/좌표가 틀렸다는 확정 신호.
        # 벽·먼 장애물 지대로 헤매는 것을 여기서 끊고 재탐색하게 한다(pad는 A 주변).
        d_a = _dist_to_a(memory, rx, ry)
        if d_a > MAX_DELIVER_DIST_FROM_A_M:
            print(f"  배달({pad_key}): A에서 {d_a:.1f}m 이탈 — 목표 정보 오류 → 중단(재탐색)")
            bad_dir = True   # 방향 자체가 틀린 확정 신호 — 끝 블록의 ray 갱신 금지
            if via == "ray":
                memory.known_pad_rays.pop(pad_key, None)   # 틀린 방향 즉시 폐기
            break
        # 진전 없음 백스톱(실측: 프로브 내내 'A거리 4.5m' 동일 — 전진 명령은 나가는데
        # pad에 전혀 가까워지지 않고 place도 안 됨): A거리 변화가 3연속 미미하면
        # 이 시도를 끊는다(방향이 접선/경계에 물린 상태 — 계속해봐야 낭비).
        if abs(d_a - prev_d_a) < 0.15:
            d_a_stall += 1
            if d_a_stall >= 3:
                print(f"  배달({pad_key}): 진전 없음(A거리 {d_a:.1f}m 정체 3연속) → 중단(재탐색)")
                bad_dir = True   # 이 방향으로는 진전 불가 — ray 갱신 금지
                break
        else:
            d_a_stall = 0
        prev_d_a = d_a

        # ── place 먼저(사용자 확정: 막힘 의심이어도 place가 최우선 — 싼 센서) ──
        # 게이트는 좌표 기반만: A 1.8m 금지(강) + 타 pad 오배달 가드(좌표 계산이라
        # 비용 0, 오배달 = 벤치마크 즉시 종료라 유지). 과거의 'VLM 사인 확인' 게이트는
        # 제거 — pad 바로 앞에선 사인이 프레임 위로 빠져 안 보이는 게 정상인데 그걸
        # place 보류 사유로 써서 시간을 태웠다(사용자 확정: 사인은 방향 힌트일 뿐).
        ok, why = _place_gate(memory, pad_key, rx, ry)
        if ok:
            outcome = await _place_and_verify(ctx, memory, pad_key)
            if outcome == "delivered":
                out.update({"placed": True, "via": via})
                await _finish_success()
                return out
            # not_placed = 아직 pallet 1.2m 밖 → 아래에서 더 전진 후 재시도.
        else:
            print(f"  배달({pad_key}): 프로브 {probe} 게이트 불통({why}) → 전진 계속")

        # ── 정지 대응(사용자 확정: 횡이동 우회 제거 — 현 맵의 pad 경로는 개활지라
        # sidestep은 시간 손해 + '찔끔찔끔' 원인): place는 위에서 이미 시도했으니,
        # 1회째는 회피 없는 raw 직진으로 밀어보고, 2연속 정지면 이번 시도를 중단한다
        # (ray는 끝 블록에서 '현 위치' 기준으로 갱신돼 다음 cycle이 이어달린다).
        if moved < 0.25:
            stalls += 1
            if stalls >= 2:
                print(f"  배달({pad_key}): 이동량 {moved:.2f}m 정지 2연속 → 이번 시도 중단(이어달리기)")
                break
            print(f"  배달({pad_key}): 이동량 {moved:.2f}m — go_to 대신 직진으로 밀기")
            try:
                await move_velocity(ctx, vx=SAFE_FWD_VX, duration_s=0.5 / SAFE_FWD_VX)
            except TimeoutError:
                pass
            skip_goto = True   # 다음 반복은 go_to 없이 바로 place 재시도
            continue
        stalls = 0

        # 방향 보정은 '힌트'로만(사용자 확정): 초반 2프로브(~1.4m)는 보정 없이
        # 전진+place만(빠름), 3번째부터 격회로 정면 1프레임 보정.
        if probe >= 2 and probe % 2 == 0:
            refined = await _refine_dir_by_sign(ctx, pad_key)
            if refined is not None:
                last_dir = refined

        # 다음 프로브 지점: 사인 방향으로 0.7m 전진(place 성공 창 2.4m라 못 건너뜀).
        rad = math.radians(last_dir)
        gx = rx + PLACE_PROBE_STEP_M * math.cos(rad)
        gy = ry + PLACE_PROBE_STEP_M * math.sin(rad)
        gx, gy = _apply_x_limit(ry, gx, gy, None)
        # 전진 목표가 A/타 pad 구조물 위에 찍히지 않게 반경 밖으로 민다.
        gx, gy = _push_goal_outside_landmarks(memory, gx, gy, exclude_pad=pad_key)

    # 프로브 소진/중단 후처리(ray 전용 — exact는 위에서 early-return).
    if not bad_dir:
        # 방향(ray)은 폐기하지 않는다(사용자 확정: pad 코앞에서 방향을 버리고 360°
        # 재스캔하는 시간 낭비 제거). 여기까지 온 '현재 위치 + 최근 보정 방향'으로
        # ray를 갱신해 다음 시도가 이 근처에서 바로 이어달리게 한다.
        memory.known_pad_rays[pad_key] = (rx, ry, last_dir)
        print(f"  배달({pad_key}): 실패 — 방향 유지·현 위치 기준 갱신(재시도 이어달리기)")
    out["via"] = via
    return out


def _deterministic_decision(observation: Observation, memory: AgentMemory) -> AgentDecision:
    """정상 흐름(집기→배달→복귀)의 기본 정책입니다. LLM은 예외 상황에서만 씁니다.

    색상은 일절 보지 않는다(사용자 확정: 색은 pick 시점의 held 색 확인만). 결정은
    '든 상태'와 'A와의 거리'만으로 갈린다 — cube는 A(컨베이어) 위에만 생성되므로
    A 근처에서 pick을 반복하는 것이 곧 cube 탐색이다(pick 에러의 거리 판정이 센서).
    """
    # cube를 들고 있으면: 맞는 pad로 배달. deliver_held_cube가 탐색+전진+place를 다 한다.
    if memory.held_color:
        color = memory.held_color
        if memory.failed_place_streak >= 3:
            return AgentDecision("recover", color, "배달 반복 실패 → recover")
        return AgentDecision("navigate_to_pad", color, "든 cube 색의 pad로 배달")

    # 빈손 + A(컨베이어)에서 멂 = 배달/드롭 직후다. 새 cube는 항상 A 위에 생성되므로
    # A 복귀가 정답이다(복귀 후 즉시 pick까지 execute가 처리).
    if memory.source_xy or memory.a_points:
        pos = observation.robot_status.robot.pose.position
        if _dist_to_a(memory, pos[0], pos[1]) > RETURN_TO_A_DIST_M:
            return AgentDecision("return_to_source", None, "빈손 + A에서 멂 → A 복귀")

    # 빈손 + A 근처: pick이 곧 탐색이다. 연속 실패 중이면(컨베이어에서 cube가 아직
    # 안 나옴) 한 박자 회전 대기 후 다시 pick.
    if memory.failed_pick_streak >= 2:
        return AgentDecision("search_cube", None, "pick 연속 실패 → 회전하며 cube 대기")
    return AgentDecision("pick_cube", None, "A 근처 → pick 시도(거리 판정은 pick이 담당)")


# ---------------------------------------------------------------------------
# 학생 TODO: LLM decision 함수
# ---------------------------------------------------------------------------
async def decide_next_action(
    task: str,
    observation: Observation,
    memory: AgentMemory,
    last_result: dict[str, Any] | None = None,
) -> AgentDecision:
    """Text LLM을 사용해 다음 상위 단계 행동을 선택합니다.

    TODO:
    - decision_context로 명확한 prompt를 만드세요.
    - menlo_runner.llm.call_llm 또는 승인된 LLM helper를 호출하세요.
      helper가 synchronous/blocking이면 await asyncio.to_thread(...)로 감싸세요.
      그래야 strict round timer가 시간 초과 시 model 대기를 중단할 수 있습니다.
    - next_action, target_color, reason이 포함된 JSON을 요구하세요.
    - parse_agent_decision으로 validate하세요.
    - Validation이 실패하면 안전한 recovery decision을 반환하세요.

    아래 fallback은 의도적으로 약하게 만들어져 있습니다. 제출 전에는 교체하세요.
    """
    fallback = _deterministic_decision(observation, memory)

    # 정상 흐름(집기→배달→복귀)의 결정은 뻔해서 LLM 왕복이 시간만 소모한다.
    # 추론형 LLM은 응답에 수십 초씩 걸리고, 그동안 로봇은 그냥 서 있는다.
    # 명확한 상황은 결정적 정책으로 즉시 움직이고, LLM은 연속 실패처럼
    # '전략이 갈리는' 예외 상황에서만 recovery 판단용으로 호출한다.
    exceptional = (
        fallback.next_action in {"recover", "stop"}
        or memory.failed_pick_streak >= 3
        or memory.failed_place_streak >= 3
    )
    if not exceptional:
        return fallback

    api_key = _tokamak_key()
    if not api_key or api_key.startswith("tok_your"):
        # 유효한 LLM key가 없으면 결정적 정책으로 동작합니다(개발/디버그용).
        return fallback

    decision_context = build_decision_context(task, observation, memory, last_result)
    # 이미 방향/좌표를 아는 pad 목록을 LLM에 알려, search_pad로 헛도는 것을 막는다.
    decision_context["known_pads"] = sorted(
        set(memory.known_pad_rays) | set(memory.known_pad_positions) | set(memory.pad_estimates)
    )

    system_prompt = (
        "You are the high-level supervisor of a humanoid warehouse robot.\n"
        "Pick exactly ONE next action. Low-level motion is handled by code.\n"
        'Reply with ONLY a JSON object: {"next_action": "...", "target_color": "...", "reason": "..."}\n'
        f"Allowed next_action: {sorted(ALLOWED_NEXT_ACTIONS)}\n"
        "Rules:\n"
        "- If held_color is set, ALWAYS choose navigate_to_pad for its matching pad "
        "(red->B, green->C, blue->D, yellow->E). The code finds the pad automatically "
        "and also places the cube. NEVER choose search_pad or place_cube while holding.\n"
        "- If not holding a cube and far from source A, choose return_to_source "
        "(new cubes always spawn at A; searching elsewhere is wasted time).\n"
        "- If not holding a cube and near A, choose pick_cube — the simulator's own "
        "1.2m range check decides success; color/vision is NOT used before picking.\n"
        "- search_cube rotates in place while waiting for a new cube on the conveyor.\n"
        "target_color may be null for search_cube and pick_cube."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(decision_context)},
    ]
    try:
        # call_llm은 blocking(requests)이므로 thread로 실행한다. 그래야 strict round
        # timer(wait_for_remaining)가 시간 초과 시 model 대기를 중단할 수 있다.
        reply = await asyncio.to_thread(call_llm, messages, api_key=api_key)
    except Exception as exc:  # 네트워크/LLM 오류 시 안전하게 fallback
        print(f"  LLM 호출 실패({exc}); 결정적 fallback 사용")
        return fallback

    decision = parse_agent_decision(reply)
    if decision is None:
        snippet = " ".join(reply.split())[:200]
        print(f"  LLM 응답 parse 실패; 결정적 fallback 사용. 원문: {snippet!r}")
        return fallback
    return decision


# ---------------------------------------------------------------------------
# 학생 TODO: observation, execution, verification, memory
# ---------------------------------------------------------------------------
async def observe_world(ctx: Any, memory: AgentMemory) -> Observation:
    """LLM과 실행 코드를 위해 현재 관찰을 수집합니다.

    TODO:
    - 언제 set_head scan을 사용할지, 언제 single frame을 사용할지 결정하세요.
    - 필요하면 VLM output, confidence, target type, search note를 추가하세요.
      Signage에는 build_signage_vlm_prompt()와 ask_vlm_about_frame()을 사용하세요.
    - 제출 code에서는 scene_state와 정확한 entity ID를 사용하지 마세요.
    """
    robot_status = await get_robot_status(ctx)
    # 카메라/색상 인식은 관찰에서 완전히 제외한다(사용자 확정: 색은 pick 시점만).
    # 결정은 '든 상태'와 'A와의 거리'(robot_status)만으로 충분하고, cube 거리 판정은
    # pick 자체가, pad 도착 판정은 place 자체가 담당한다 → 사이클이 매우 빨라진다.
    return Observation(robot_status=robot_status, detections=[])


async def verify_outcome(ctx: Any, decision: AgentDecision, action_result: dict[str, Any]) -> dict[str, Any]:
    """마지막 action이 성공한 것처럼 보이는지 확인합니다.

    TODO:
    - 중요한 action 뒤에는 다시 observe하세요.
    - robot_status, camera evidence, SDK result status를 확인하세요.
    - 다음 LLM call이 recovery에 사용할 수 있는 정보를 반환하세요.
    """
    held = await get_held_cube_info(ctx)
    status = await get_robot_status(ctx)
    pos = status.robot.pose.position
    return {
        "decision": decision.__dict__,
        "action_result": action_result,
        "delivered_count": await get_delivered_count(ctx),
        "held_cube": held,
        "held_color": held["color"] if held else None,
        "robot_xy": [pos[0], pos[1]],
    }


def update_memory(
    memory: AgentMemory,
    observation: Observation,
    decision: AgentDecision,
    verified: dict[str, Any],
) -> None:
    """각 cycle 뒤 지속 상태를 update합니다.

    TODO:
    - completed cube, held color, failed attempt, recovery history를 추적하세요.
    - interim/final presentation에서 보여줄 수 있는 간결한 log를 남기세요.
    """
    if "delivered_count" in verified:
        memory.delivered_count = int(verified["delivered_count"])
    memory.held_color = verified.get("held_color")
    # 빈손이 되면(배달/내려놓기) 배달 실패 카운터를 초기화한다.
    if memory.held_color is None:
        memory.failed_place_streak = 0

    action_result = verified.get("action_result", {})
    action = action_result.get("action")

    # pick 성공/실패 추적. auto_pick은 return_to_source·navigate_to_cube·배달 성공 복귀
    # 어디서든 나올 수 있으므로 action 종류와 무관하게 존재 여부로 판정한다.
    if action == "pick_cube" or "auto_pick" in action_result:
        if memory.held_color is not None:   # 집기 성공(손에 cube가 들림)
            memory.failed_pick_streak = 0
            rxy = verified.get("robot_xy")
            if rxy:
                # A 관측점만 누적(place 가드용). 복귀 좌표는 갱신하지 않는다 —
                # pick 재시도 전진으로 성공 위치가 벨트 쪽으로 파고들며 source가
                # 표류해 복귀 go_to가 컨베이어에 박히던 버그(3~4번째부터 정지) 방지.
                _mark_a_point(memory, rxy[0], rxy[1], set_source=False)
        else:
            memory.failed_pick_streak += 1
    elif action == "place_cube":
        if memory.held_color is None:
            memory.failed_place_streak = 0
        else:
            memory.failed_place_streak += 1
    elif action in {"search_cube", "search_pad", "recover", "skip_target"}:
        memory.failed_pick_streak = 0
        memory.failed_place_streak = 0

    # 배달 시도가 통째로 실패하면(cube를 여전히 든 채 종료) 방향/추정이 틀린 것일 수
    # 있다 → 2회 연속이면 폐기하고 다음 시도 때 lazy 재탐색하게 한다.
    if action == "navigate_to_pad":
        if action_result.get("placed") or memory.held_color is None:
            memory.failed_nav_streak = 0
        else:
            # 방향(ray)은 여기서 폐기하지 않는다(사용자 확정: pad 코앞에서 방향을
            # 버리고 360° 재스캔하는 시간 낭비 제거). deliver가 실패 시 '현재 위치 +
            # 최근 보정 방향'으로 ray를 직접 갱신해 다음 시도가 이어달린다. 반복
            # 실패의 안전망은 failed_place_streak(≥3 → recover/LLM)가 담당한다.
            memory.failed_place_streak += 1

    memory.logs.append({
        "observation": {
            "visible_count": len(observation.detections),
            "note": observation.note,
            "delivered_count": memory.delivered_count,
            "held_color": memory.held_color,
        },
        "llm_decision": decision.__dict__,
        "verified": verified,
    })

# ---------------------------------------------------------------------------
# LEVEL 1 학생 TODO: coordinate-guided action 구현
# ---------------------------------------------------------------------------
# Level 1은 go_to를 사용할 수 있지만 observation으로 추정한 coordinate에만 사용할 수 있습니다.
# Entity ID, scene_state, ground-truth object coordinate를 사용하지 마세요.


def estimate_target_xy_from_observation(observation: Observation, target_color: str | None) -> tuple[float, float] | None:
    """Camera observation으로 target world coordinate를 추정합니다.

    구현: full bearing(image angle + head yaw)으로 방향을, 지면거리 삼각법
    (_ground_distance_m — 대상이 바닥에 있다는 가정 아래 카메라 높이와 내려본
    각도로 거리 계산)으로 거리를 얻어 world x/y로 변환한다. 수평선 근처라
    거리 추정이 불가능하면 None. 이 추정치는 '초기 go_to 목표'로만 쓰고,
    최종 접근/place는 시각 확인(place 게이트)이 담당한다.
    """
    status = observation.robot_status
    pose = status.robot.pose
    rx, ry = pose.position[0], pose.position[1]
    yaw_deg = pose.yaw_deg

    det = _largest_of_color(observation.detections, target_color) or _largest_any(observation.detections)
    if det is None:
        return None

    # 규칙: image angle_deg > 0 = 오른쪽 = 시계방향 = yaw 감소.
    bearing = getattr(det, "full_bearing_deg", det.angle_deg)
    world_deg = yaw_deg - bearing

    # blob 크기로 거리(대략)를 추정한다. 상수 250은 실측(pad 2~4m 거리에서 area
    # 4천~1만대)에 맞춘 보정값. 정밀한 지면거리 추정은 스캔 경로(_ground_distance_m,
    # 프레임 크기를 아는 곳)가 담당하고, 이 함수는 초기 추정/로그용이다.
    area = max(int(getattr(det, "blob_area", 0)), 1)
    distance = max(0.8, min(8.0, 250.0 / math.sqrt(area)))

    rad = math.radians(world_deg)
    return (rx + distance * math.cos(rad), ry + distance * math.sin(rad))


async def go_to_xy(ctx: Any, x: float, y: float) -> Any:
    """Coordinate-based go_to입니다. 학생 시스템이 추정한 x/y에만 사용하세요.

    timeout을 starter 기본 300s에서 크게 줄였다: go_to가 장애물·전도로 끝나지
    못하면 300초를 통째로 잃는다("로봇이 아예 멈춰버림"). 짧게 잘라 TimeoutError로
    빨리 실패시키고, 호출부의 막힘 감지/우회가 이어받게 한다.
    """
    return await ctx.invoke(
        "go_to",
        {
            "target": {
                "kind": "pose",
                "pose": {"frame_id": "world", "position": [x, y, 0]},
            }
        },
        timeout_s=GO_TO_TIMEOUT_S,
    )


async def execute_decision(
    ctx: Any,
    decision: AgentDecision,
    observation: Observation,
    memory: AgentMemory,
) -> dict[str, Any]:
    """검증된 LLM 결정 하나를 Level 1 robot 행동으로 변환합니다.

    TODO:
    - Search action에서는 안전하게 scan하거나 reposition하세요.
    - Navigation action에서는 vision으로 x/y를 추정하고 go_to_xy를 호출하세요.
    - Pick/place action에서는 robot이 intended target 가까이에 있는지 verify하세요.
    - recover/skip/stop은 팀 policy에 맞게 구현하세요.
    """
    action = decision.next_action
    color = decision.target_color

    # fallen 가드: 이 시뮬레이터는 재기립 skill이 없어(확인됨) fallen이면 pick/place가
    # 영구 실패한다. 관찰 시점 상태로 즉시 판별해 헛시도를 막는다(recover류는 예외).
    # 최종 종료는 tracker.robot_fall_reason이 cycle 경계에서 담당한다.
    if action not in {"recover", "skip_target", "stop"} and _is_fallen(observation.robot_status):
        return {"action": action, "status": "fallen", "reason": "robot fallen — 이 sim은 재기립 불가"}

    # 탐색: 제자리 회전으로 시야를 바꾼다(cube는 A 위에 생성되므로 방향만 바꿔도 보인다).
    if action in {"search_cube", "search_pad"}:
        # 안전망: 빈손으로 A에서 멀면 회전해 봐야 cube가 안 보인다 → A 복귀로 전환.
        if memory.held_color is None and (memory.source_xy or memory.a_points):
            pos = observation.robot_status.robot.pose.position
            if _dist_to_a(memory, pos[0], pos[1]) > RETURN_TO_A_DIST_M:
                print("  search: 빈손 + A에서 멂 → 회전 대신 A 복귀")
                quick_pick = await _return_home_and_quick_pick(ctx, memory)
                out_search: dict[str, Any] = {"action": action, "status": "returned_to_source"}
                if quick_pick:
                    out_search["auto_pick"] = quick_pick
                return out_search
        # SDK 특성상 회전에는 vx≈0.2 동반 필수. duration을 짧게 둬 creep을 제한한다.
        await move_velocity(ctx, vx=TURN_VX, wz=SAFE_TURN_WZ, duration_s=1.5)
        memory.search_turns += 1
        return {"action": action, "status": "rotated"}

    # A(컨베이어) 복귀: 배달/드롭 후 빈손이 되면 cube가 생성되는 A로 돌아가
    # pick 거리까지 접근해 바로 집는다(사이클 오버헤드 절약).
    if action == "return_to_source":
        quick_pick = await _return_home_and_quick_pick(ctx, memory)
        out_rts: dict[str, Any] = {
            "action": action,
            "status": "returned" if memory.source_xy else "no_source",
        }
        if quick_pick:
            out_rts["auto_pick"] = quick_pick
        return out_rts

    # navigate_to_cube(LLM이 고를 수 있음): 색 추종 접근은 폐지됐다(사용자 확정) —
    # cube는 A 위에만 있으므로 'A 복귀 + 즉시 pick'과 동일하게 처리한다.
    if action == "navigate_to_cube":
        quick_pick = await _return_home_and_quick_pick(ctx, memory)
        out_ntc: dict[str, Any] = {"action": action, "status": "redirected_to_source"}
        if quick_pick:
            out_ntc["auto_pick"] = quick_pick
        return out_ntc

    # pad로 배달: deliver_held_cube가 '성공/명시적 실패까지 목표 유지'로 처리한다.
    if action == "navigate_to_pad":
        held = await get_held_cube_info(ctx)
        if held is None:
            # 실제로 안 들고 있으면 place가 가짜 성공할 수 있으므로 여기서 막는다.
            return {"action": action, "status": "not_holding", "reason": "cube 없음 → 먼저 집기"}
        return await deliver_held_cube(ctx, memory, held["color"])

    if action == "pick_cube":
        return {"action": "pick_cube", "result": await _pick_with_retry(ctx)}

    if action == "place_cube":
        # LLM이 직접 place를 고른 경우에도 게이트를 통과해야만 놓는다(오배달 방지).
        held = await get_held_cube_info(ctx)
        if held is None:
            return {"action": "place_cube", "status": "not_holding"}
        pad_key = _pad_key_for_color(held["color"]) or "pad_?"
        st = await get_robot_status(ctx)
        rx, ry = st.robot.pose.position[0], st.robot.pose.position[1]
        ok, why = _place_gate(memory, pad_key, rx, ry)
        if not ok:
            return {"action": "place_cube", "status": "gate_blocked", "reason": why}
        outcome = await _place_and_verify(ctx, memory, pad_key)
        return {"action": "place_cube", "status": outcome}

    if action == "recover":
        # 진행 중 action 취소 + 잠시 대기(물리 안정) 후 살짝 물러난다.
        try:
            await cancel_action(ctx)
        except Exception:
            pass
        await asyncio.sleep(2.0)
        try:
            await move_velocity(ctx, vx=-0.15, duration_s=0.8)
        except TimeoutError:
            pass
        # 재기립 skill이 없으므로 "recovered"를 무조건 보고하지 않고 정직하게 재확인한다.
        try:
            status_after = await get_robot_status(ctx)
        except Exception:
            return {"action": "recover", "status": "unknown"}
        if _is_fallen(status_after):
            return {"action": "recover", "status": "still_fallen", "unrecoverable": True}
        return {"action": "recover", "status": "recovered"}

    if action == "skip_target":
        if color and color not in memory.skipped_colors:
            memory.skipped_colors.append(color)
        return {"action": "skip_target", "status": "skipped", "color": color}

    return {"action": action, "status": "no_op"}


async def run_agent(
    ctx: Any,
    *,
    max_cycles: int = 10_000,
    completion: CompletionConfig | None = None,
) -> AgentMemory:
    """얇은 observe-LLM-act loop입니다. 이 loop만이 아니라 TODO 함수들을 수정하세요."""
    memory = AgentMemory()
    last_result: dict[str, Any] | None = None
    tracker = CompletionTracker(completion) if completion is not None else None

    async def run_step(awaitable: Any, label: str) -> Any:
        if tracker is None:
            return await awaitable
        return await tracker.wait_for_remaining(awaitable, label)

    # ---- 시작 시퀀스(라운드 타이머는 첫 cycle에서 시작 — 이 구간은 타이머 전) ----
    # 전략 큰 틀: (1) 스폰이 어디든 A(컨베이어)로 이동해 source 확정 →
    # (2) A 앞 한 바퀴 survey로 4개 pad 방향+지면거리 좌표 추정(맵 특성상 A에서
    # 4개 사인이 모두 보임) → (3) 첫 cube를 바로 집고 cycle 진입.
    # 이후 cycle은 '집기→배달→즉시 A 복귀' 반복이 기본 흐름이다.
    print("[Startup] 시작 시퀀스 개시: A 탐색·확보 → pad survey → 첫 cube pick")
    # 연결이 순간적으로 흔들려 한 단계가 실패해도(실측: RPC 무응답으로 startup 통째
    # 중단 → pad 정보 없이 cycle 진입) 나머지 단계는 계속 진행되도록 단계별로 감싼다.
    for label, stage in (
        ("no-go 등록", _load_no_go_zones(ctx, memory)),
        ("A 확보", ensure_at_source(ctx, memory)),
        ("pad survey", survey_pads(ctx, memory)),
    ):
        try:
            await stage
        except Exception as exc:
            print(f"[Startup] {label} 실패({exc}) — 다음 단계로 계속")
    try:
        # ensure_at_source가 pick까지 성공(A 확정 증거)했으면 quick pick은 생략한다.
        held0 = await get_held_cube_info(ctx)
        if held0 is None:
            await _return_home_and_quick_pick(ctx, memory)
            held0 = await get_held_cube_info(ctx)
        # 여기서 집은 결과는 아직 update_memory를 안 탔으므로 held를 즉시 동기화한다.
        # 안 하면 첫 사이클이 '빈손'으로 착각해 이미 든 cube를 또 집으려 든다.
        memory.held_color = held0["color"] if held0 else None
        if memory.held_color:
            print(f"[Startup] 시작 cube 확보({memory.held_color}) → 첫 cycle에서 바로 배달")
    except Exception as exc:
        print(f"[Startup] 시작 pick 실패({exc}) — cycle에서 이어감")

    consecutive_timeouts = 0
    max_consecutive_timeouts = 5
    for cycle in range(1, max_cycles + 1):
        print(f"\n[Level 1] Cycle {cycle}")
        try:
            if tracker is not None:
                first_cycle = tracker.started_at is None
                tracker.start_first_cycle()
                if first_cycle:
                    tracker.print_start()
                reason = await tracker.stop_reason_from_scene(ctx)
                if reason is not None:
                    tracker.mark_ended(reason)
                    print(f"Completion target reached before cycle action: {reason}.")
                    break

            observation = await run_step(observe_world(ctx, memory), "observe_world")
            decision = await run_step(
                decide_next_action(TASK, observation, memory, last_result),
                "LLM decision",
            )
            print("LLM decision:", decision)

            if decision.next_action == "stop":
                break

            action_result = await run_step(
                execute_decision(ctx, decision, observation, memory),
                "execute action",
            )
            verified = await run_step(
                verify_outcome(ctx, decision, action_result),
                "verify outcome",
            )
            update_memory(memory, observation, decision, verified)
            last_result = verified
            consecutive_timeouts = 0
            if action_result.get("unrecoverable"):
                # fallen은 이 sim에서 영구적 — 남은 시간을 헛시도로 낭비하지 않는다.
                print("  [Fatal] 로봇 fallen 확정 → run 조기 종료")
                break
            if tracker is not None:
                reason = await tracker.stop_reason_from_scene(ctx)
                if reason is not None:
                    tracker.mark_ended(reason)
                    print(f"Completion target reached after cycle action: {reason}.")
                    break
        except CompletionTimeout as exc:
            if tracker is not None:
                tracker.mark_ended(str(exc))
            print(f"Completion timer expired: {exc}.")
            break
        except (TimeoutError, RuntimeError) as exc:
            # (CompletionTimeout이 아닌) SDK/viewer 연결 일시 장애 — SDK는 RPC 무응답을
            # RuntimeError("tools_call got no reply")로도 던진다(실측). 한 cycle을
            # 버리고 계속하되, 연속되면 연결이 끊긴 것으로 보고 종료한다.
            consecutive_timeouts += 1
            print(
                f"  [연결] cycle {cycle} 타임아웃({exc}); "
                f"연속 {consecutive_timeouts}/{max_consecutive_timeouts}회"
            )
            if consecutive_timeouts >= max_consecutive_timeouts:
                print("  [연결] 연속 타임아웃 과다 → viewer/네트워크 끊김으로 보고 종료합니다.")
                break
            await asyncio.sleep(1.0)
            continue

    if tracker is not None:
        try:
            await tracker.print_summary_from_scene(ctx)
        except TimeoutError:
            print("완료 요약을 읽지 못했습니다(scene_state 타임아웃).")
    return memory


def _ask(text: str, default: str = "") -> str:
    """공식 evaluation_setup._prompt와 동일한 동작의 로컬 입력 helper."""
    suffix = f" [{default}]" if default else ""
    try:
        value = input(f"{text}{suffix}: ").strip()
    except EOFError:
        value = ""
    return value or default


async def _prepare_round_and_start(ctx: Any, level: int) -> CompletionConfig:
    """공식 prepare_evaluation_round와 같은 흐름 + 시작 위치 go_to 실패 시 재시도.

    공용 파일(evaluation_setup.py)은 수정하지 않고 공개 함수들을 그대로 조합한다.
    실측 문제: 옵션의 시작 좌표가 격자 선반(밑 뚫림) 영역 근처로 샘플링되면 내장
    go_to가 'failed'로 끝나 로봇이 스폰 자리에 남는다 → no-go 우회 waypoint를 거쳐
    재시도해서 공유 평가 시작 위치를 실제로 적용한다.
    """
    env_round = os.environ.get("MENLO_EVAL_ROUND")
    round_name = normalize_round_name(
        env_round or _ask("Round (round1/round2/round3/manual)", DEFAULT_ROUND)
    )
    manual_seconds: float | None = None
    if round_name == "manual":
        env_seconds = os.environ.get("MENLO_EVAL_SECONDS")
        seconds_text = env_seconds or _ask(
            "Manual round time in seconds", str(ROUND_TIME_LIMITS_S[DEFAULT_ROUND])
        )
        manual_seconds = float(seconds_text)

    env_option = os.environ.get("MENLO_EVAL_OPTION")
    option_text = env_option if env_option is not None else _ask(
        f"Evaluation setup option 1-{ROUND_OPTION_COUNT} (blank to skip shared setup)", ""
    )
    if option_text:
        setup_option = validate_setup_option(int(option_text))
        setup = choose_round_evaluation_setup(level, round_name, setup_option)
        setup = await apply_clear_round_start_from_layout(ctx, setup, round_name, setup_option)

        print("=" * 60)
        print("Evaluation setup")
        print(f"round: {round_name}")
        print(f"setup_option: {setup_option}")
        print(f"level: {setup.level}")
        print(f"cube_color_order_key: {setup.cube_color_order_key}")
        print(f"start_xy: ({setup.start_x:+.3f}, {setup.start_y:+.3f})")
        print(f"obstacle_clearance_m: {DEFAULT_OBSTACLE_CLEARANCE_M:.2f}")
        print("=" * 60)

        await reload_current_scene(ctx)
        _ask(
            "In the viewer seed box, enter the cube_color_order_key above, "
            "apply/reset the scene, then press Enter here..."
        )
        result = await go_to_start_position(ctx, setup)
        if str(getattr(result, "status", result)) != "done":
            # 내장 go_to 실패(경로 못 찾음) → no-go zone 우회 경유로 재시도.
            zones = list(MANUAL_NO_GO_ZONES) + await _fetch_layout_no_go_zones(ctx)
            print(f"[Setup] 시작 위치 go_to 실패 → 우회 경유 재시도(회피 영역 {len(zones)}개)")
            try:
                await go_to_xy_safe(ctx, zones, setup.start_x, setup.start_y)
                st = await get_robot_status(ctx)
                d = math.hypot(
                    st.robot.pose.position[0] - setup.start_x,
                    st.robot.pose.position[1] - setup.start_y,
                )
                print(f"[Setup] 재시도 후 시작 좌표까지 {d:.2f}m"
                      + ("" if d <= 1.0 else " — 도달 실패, 현재 위치에서 시작"))
            except Exception as exc:
                print(f"[Setup] 재시도 실패({exc}) — 현재 위치에서 시작합니다")
    else:
        print("Shared evaluation setup skipped; using the current scene and robot pose.")

    return completion_config_for_round(
        level,
        round_name=round_name,
        manual_seconds=manual_seconds,
        max_delivered_cubes=DEFAULT_MAX_DELIVERED_CUBES,
    )


async def run(ctx: Any) -> None:
    print(TASK)
    print("Level 1 adaptive-navigation project starter 실행")
    completion = await _prepare_round_and_start(ctx, level=1)
    memory = await run_agent(
        ctx,
        max_cycles=10_000,
        completion=completion,
    )
    print("\n실행 완료.")
    print(f"Delivered count: {memory.delivered_count}")
    print("Logs:")
    for item in memory.logs:
        print(item)



