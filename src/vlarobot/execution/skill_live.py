"""Bounded oracle-assisted learned clear-scene TRAIN diagnostic."""

import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from vlarobot.backends.webots.config import (
    ARM_JOINTS,
    CAN_RADIUS_M,
    CLOSE_ALIGN_TOL,
    GRIPPER_OPEN,
    LIFT_MIN,
    PLACE_TOLERANCE_M,
    PLACE_WORLD,
    SETTINGS,
    TIME_STEP,
)
from vlarobot.backends.worldmind_bindings import (
    CORRECTED_REGISTRATION_RELATIVE,
    CORRECTED_REGISTRATION_SHA256,
    _corrected_forward,
    corrected_kinematics,
)
from vlarobot.core.types import (
    Action,
    ApplyResult,
    GripperCmd,
    GroundTruth,
    JointTarget,
    ObjectState,
    Observation,
    Pose3D,
    SceneState,
    Vec3,
    WorldState,
)
from vlarobot.eval.metrics import wilson_interval
from vlarobot.eval.runner import EvalEpisode, build_episode_plan
from vlarobot.eval.vla_metrics import final_can_outcome
from vlarobot.execution.demo_collection import write_json
from vlarobot.execution.episode_runner import launch_webots_session
from vlarobot.execution.skill_empirical import FORECAST_PROFILE, forecast_candidate
from vlarobot.execution.skill_proxy import (
    CLEARANCE_MAX_RISE_M,
    CLEARANCE_TARGET_MARGIN_M,
    PROFILE_ID,
    clearance_path_passes,
    command_proxy,
    placement_clearance_offset_m,
    transit_floor_m,
)
from vlarobot.execution.skill_selection import UtilityModel, enumerate_skills
from vlarobot.execution.skills import (
    EMPIRICAL_SKILLS,
    HOME_VERIFICATION_TOLERANCE_RAD,
    CommandAudit,
    Skill,
    SkillAction,
    SkillExecutor,
    require_v4_registration,
    v4_simulator_environment,
)
from vlarobot.execution.worldmind_pipeline import _inverse_pose
from vlarobot.risk.gate import CandidateAssessment, RiskGate
from vlarobot.world_model.rollout import Trajectory, compose, rotate

ATTACHMENT_FRAME = "measured-finger-midpoint-in-registered-tool-axes-v1"
CLEARANCE_POLICY = "bounded-vertical-held-can-v1"
MAX_DECISIONS = 20
MAX_SIMULATOR_TICKS = 1140
MAX_REPEATED_NO_PROGRESS = 4
DESCEND_TRAJECTORY_POLICY = "world-anchored-descend-with-live-tilt-v1"
BUDGET_POLICY = "20-skill-boundaries-1140-ticks-four-stalls-v1"
WAYPOINT_FORECAST_POLICY = "admission-evidenced-action-audited-joint-path-v2"

_TARGETS = {
    Skill.APPROACH: "pregrasp",
    Skill.DESCEND: "grasp",
    Skill.LIFT: "lift",
    Skill.TRANSFER: "transit",
    Skill.LOWER: "place_descend",
    Skill.RETREAT: "retreat",
}


class _PreviewBackend:
    """Nominal waypoint settle for offline preview; every transition is forecast separately."""

    def __init__(self, observation: Observation, truth: GroundTruth) -> None:
        self.observation = observation
        self.truth = truth

    def get_ground_truth(self) -> GroundTruth:
        return self.truth

    def apply(self, action: Action) -> ApplyResult:
        robot = self.observation.robot
        if isinstance(action, JointTarget):
            joints = robot.joint_pos | action.q
            robot = replace(robot, joint_pos=joints, ee_pose=_corrected_forward(joints))
        elif isinstance(action, GripperCmd):
            robot = replace(robot, gripper_opening=action.opening)
        else:
            return ApplyResult(False, "unsupported preview command")
        self.observation = replace(self.observation, robot=robot)
        return ApplyResult(True)

    def step(self, n_steps: int = 1) -> Observation:
        self.observation = replace(
            self.observation, t=self.observation.t + n_steps * TIME_STEP / 1000
        )
        return self.observation


def _finger_frame_world(observation: Observation) -> Pose3D | None:
    robot = observation.robot
    base = robot.base_pose_world
    midpoint = robot.diagnostics.get("finger_midpoint_world_xyz_m")
    if base is None or not isinstance(midpoint, (list, tuple)) or len(midpoint) != 3:
        return None
    position = np.asarray(midpoint, dtype=float)
    if not np.all(np.isfinite(position)):
        return None
    orientation = compose(base, robot.ee_pose).orientation
    return Pose3D(Vec3(*map(float, position)), orientation)


def measured_attachment(
    before: Observation,
    after: Observation,
    can_before_world: Vec3,
    can_after_world: Vec3,
    *,
    previous_offset: np.ndarray | None = None,
) -> np.ndarray | None:
    """Establish attachment by lifting, then refresh it on measured carrying motion."""
    old_tool, new_tool = _finger_frame_world(before), _finger_frame_world(after)
    if old_tool is None or new_tool is None:
        return None
    if not 0.002 < after.robot.gripper_opening < GRIPPER_OPEN - 0.002:
        return None
    tool_delta = new_tool.position.as_array() - old_tool.position.as_array()
    can_delta = can_after_world.as_array() - can_before_world.as_array()
    can_in_tool = compose(_inverse_pose(new_tool), Pose3D(can_after_world, (0.0, 0.0, 0.0, 1.0)))
    offset = can_in_tool.position.as_array()
    separation_error = np.linalg.norm(can_delta - tool_delta)
    if previous_offset is None:
        valid = can_delta[2] >= LIFT_MIN and separation_error <= CAN_RADIUS_M
    else:
        diameter = 2 * CAN_RADIUS_M
        valid = (
            min(np.linalg.norm(can_delta), np.linalg.norm(tool_delta)) >= LIFT_MIN
            and separation_error <= diameter
            and np.linalg.norm(offset) <= diameter
        )
    return offset if valid else None


def grasp_evidence(
    observation: Observation,
    grasp_base: np.ndarray,
    *,
    measured_can_base: Pose3D | None = None,
    attachment_offset: np.ndarray | None = None,
) -> bool:
    """Require current aperture plus alignment or a still-observed measured attachment."""
    robot = observation.robot
    if attachment_offset is not None:
        base = robot.base_pose_world
        return bool(
            base is not None
            and measured_can_base is not None
            and _attachment_matches(
                observation, compose(base, measured_can_base), attachment_offset
            )
        )
    if robot.gripper_holding is not None:
        return robot.gripper_holding
    if not 0.002 < robot.gripper_opening < GRIPPER_OPEN - 0.002:
        return False
    return bool(np.linalg.norm(robot.ee_pose.position.as_array() - grasp_base) < CLOSE_ALIGN_TOL)


def generate_candidates(
    executor: SkillExecutor,
    backend,
    observation: Observation,
    state: WorldState,
    *,
    can_rise_m: float,
    measured_can_base: Pose3D | None = None,
    attachment_offset: np.ndarray | None = None,
) -> tuple[SkillAction, ...]:
    """Use current geometry and aperture, independent of the previous task phase."""
    base = observation.robot.base_pose_world
    if base is None:
        raise ValueError("missing base transform")
    can_world = compose(base, state.scene.objects[0].pose).position.as_array()
    anchors = executor._base_frame_targets(backend, observation, can_world=can_world)
    targets = {skill: Vec3(*map(float, anchors[key])) for skill, key in _TARGETS.items()}
    # Retreat clears a low tool locally. Traversing to the placement hover is a separate skill.
    tool_pose = state.robot.ee_pose.position
    retreat_z = max(tool_pose.z, targets[Skill.APPROACH].z, targets[Skill.RETREAT].z)
    targets[Skill.RETREAT] = replace(tool_pose, z=retreat_z)
    plausible_grasp = grasp_evidence(
        observation,
        anchors["grasp"],
        measured_can_base=measured_can_base,
        attachment_offset=attachment_offset,
    )
    grasp = targets[Skill.DESCEND].as_array()
    tool = tool_pose.as_array()
    if (
        state.robot.gripper_opening < GRIPPER_OPEN - 0.002
        or np.linalg.norm((tool - grasp)[:2]) > CAN_RADIUS_M + CLOSE_ALIGN_TOL
        or tool[2] <= grasp[2]
    ):
        targets.pop(Skill.DESCEND)
    lower = targets[Skill.LOWER].as_array()
    if np.linalg.norm((tool - lower)[:2]) > PLACE_TOLERANCE_M or tool[2] <= lower[2]:
        targets.pop(Skill.LOWER)
    if not plausible_grasp:
        for carry in (Skill.LIFT, Skill.TRANSFER, Skill.LOWER):
            targets.pop(carry, None)
    if can_rise_m < LIFT_MIN:
        targets.pop(Skill.TRANSFER, None)
        targets.pop(Skill.LOWER, None)
    else:
        targets.pop(Skill.LIFT, None)
    state = replace(state, robot=replace(state.robot, gripper_holding=plausible_grasp))
    candidates = enumerate_skills(
        state,
        targets,
        position_tolerance_m=0.02,
        open_tolerance_m=0.002,
        open_position_m=GRIPPER_OPEN,
    )
    approach = targets[Skill.APPROACH]
    offset = replace(approach, y=approach.y + CAN_RADIUS_M)
    tool = state.robot.ee_pose.position.as_array()
    alternate = (
        (SkillAction(Skill.APPROACH, offset),)
        if np.linalg.norm(offset.as_array() - tool) > 0.02
        else ()
    )
    lower_alternative = ()
    if Skill.LOWER in targets:
        lifted_target = targets[Skill.LOWER].as_array() + rotate(
            np.asarray(_inverse_pose(base).orientation),
            np.array((0.0, 0.0, placement_clearance_offset_m())),
        )
        lower_alternative = (SkillAction(Skill.LOWER, Vec3(*map(float, lifted_target))),)
    return (
        *(
            candidate
            for candidate in candidates
            if candidate.skill not in (Skill.OPEN, Skill.RELEASE) or can_rise_m < LIFT_MIN
        ),
        *alternate,
        *lower_alternative,
    )


def approach_progress_score(
    raw_score: float, candidate: SkillAction, can_base: Vec3, best_gap_m: float | None
) -> float:
    """Discount another approach that cannot improve the measured current approach streak."""
    if candidate.skill is not Skill.APPROACH or best_gap_m is None:
        return raw_score
    target = candidate.target_base
    assert target is not None
    target_gap = float(np.linalg.norm((target.as_array() - can_base.as_array())[:2]))
    remaining_gain = best_gap_m - target_gap
    if remaining_gain > CLOSE_ALIGN_TOL:
        return raw_score
    return min(raw_score, (remaining_gain - CLOSE_ALIGN_TOL) / CAN_RADIUS_M)


def release_progress_score(raw_score: float, candidate: SkillAction, can_world: Vec3) -> float:
    """Treat releasing away from the destination as recovery with no placement credit."""
    if candidate.skill is not Skill.RELEASE:
        return raw_score
    error = float(np.linalg.norm(can_world.as_array() - np.asarray(PLACE_WORLD)))
    return min(raw_score, 0.0) if error > PLACE_TOLERANCE_M else raw_score


def close_progress_score(
    raw_score: float,
    candidate: SkillAction,
    aperture_m: float,
    grasp_available: bool,
) -> float:
    """A settled closed or grasping hand earns no added progress for another close."""
    if candidate.skill is Skill.CLOSE and (aperture_m <= 0.002 or grasp_available):
        return min(raw_score, 0.0)
    return raw_score


def _clearance_target(observation: Observation, floor: float) -> SkillAction | None:
    base = observation.robot.base_pose_world
    if base is None:
        return None
    tool = observation.robot.ee_pose.position
    slack = compose(base, observation.robot.ee_pose).position.z - floor
    rise = CLEARANCE_TARGET_MARGIN_M - slack
    if slack >= 0 or not 0 < rise <= CLEARANCE_MAX_RISE_M:
        return None
    displacement = rotate(np.asarray(_inverse_pose(base).orientation), np.array((0, 0, rise)))
    return SkillAction(Skill.CLEARANCE_LIFT, Vec3(*map(float, tool.as_array() + displacement)))


def _attachment_matches(
    observation: Observation, can_world: Pose3D, offset: np.ndarray | None
) -> bool:
    frame = _finger_frame_world(observation)
    if frame is None or offset is None:
        return False
    robot = observation.robot
    if robot.gripper_holding is False or not 0.002 < robot.gripper_opening < GRIPPER_OPEN - 0.002:
        return False
    measured = compose(_inverse_pose(frame), can_world)
    return bool(np.linalg.norm(measured.position.as_array() - offset) < CLOSE_ALIGN_TOL)


def _attached(observation: Observation, truth: GroundTruth, offset: np.ndarray | None) -> bool:
    return _attachment_matches(observation, truth.object_poses["CAN"], offset)


def _attachment_sample(
    observation: Observation,
    truth: GroundTruth,
    offset: np.ndarray | None,
    floor: float,
) -> dict:
    robot = observation.robot
    base = robot.base_pose_world
    can = truth.object_poses["CAN"]
    tool = compose(base, robot.ee_pose) if base is not None else None
    relative = compose(_inverse_pose(tool), can) if tool is not None else None
    fingers = _finger_frame_world(observation)
    in_fingers = compose(_inverse_pose(fingers), can) if fingers is not None else None
    residual = (
        float(np.linalg.norm(in_fingers.position.as_array() - offset))
        if in_fingers is not None and offset is not None
        else None
    )
    diagnostics = robot.diagnostics
    return {
        "sim_time_s": observation.t,
        "physics_step": diagnostics.get("physics_step_count"),
        "base_world": asdict(base) if base is not None else None,
        "tool_base": asdict(robot.ee_pose),
        "tool_world": asdict(tool) if tool is not None else None,
        "can_world": asdict(can),
        "can_tool": asdict(relative) if relative is not None else None,
        "can_attachment_frame": asdict(in_fingers) if in_fingers is not None else None,
        "attachment_frame": ATTACHMENT_FRAME,
        "gripper_opening_m": robot.gripper_opening,
        "gripper_holding": robot.gripper_holding,
        "contact_nodes": diagnostics.get("contact_nodes"),
        "finger_joint_sensor_rad": diagnostics.get("finger_joint_sensor_rad"),
        "finger_force_n": diagnostics.get("finger_force_n"),
        "arm7_solid_world_m": diagnostics.get("arm_7_joint_ground_truth_world_xyz_m"),
        "arm7_solid_rotation_world": diagnostics.get("arm_7_joint_ground_truth_orientation_rows"),
        "pad_midpoint_world_m": diagnostics.get("pad_midpoint_arm7_solid_measured_world_xyz_m"),
        "finger_midpoint_world_m": diagnostics.get("finger_midpoint_world_xyz_m"),
        "attachment_reference_finger_m": None if offset is None else offset.tolist(),
        "attachment_residual_m": residual,
        "attachment_threshold_m": CLOSE_ALIGN_TOL,
        "attachment_pass": _attached(observation, truth, offset),
        "transit_floor_world_m": floor,
        "measured_transit_clearance_m": None if tool is None else tool.position.z - floor,
    }


def _waypoint_retry_eligible(
    skill: Skill, aperture_m: float, can_rise_m: float, attached: bool
) -> bool:
    if skill in (Skill.APPROACH, Skill.RETREAT, Skill.DESCEND):
        return aperture_m >= GRIPPER_OPEN - 0.002 and can_rise_m < LIFT_MIN
    return skill in (Skill.TRANSFER, Skill.LOWER) and attached and can_rise_m >= LIFT_MIN


def _waypoint_forecast(
    nominal: Trajectory | None,
    audited: list[Trajectory],
    *,
    preflight_passed: bool,
) -> tuple[Trajectory | None, tuple[str, ...] | None]:
    if (
        nominal is None
        or nominal.hard_reasons != ("ik-joint-safety-veto",)
        or not preflight_passed
        or not audited
        or any(
            len(path.states) <= 1 or set(path.hard_reasons) - {"unverified-arm-sweep"}
            for path in audited
        )
    ):
        return nominal, None
    # Preserve the nominal model's stationary CAN estimate and its observation source.
    scene = nominal.states[0].scene
    terminal = audited[-1]
    return (
        replace(terminal, states=tuple(replace(state, scene=scene) for state in terminal.states)),
        nominal.hard_reasons,
    )


def _descend_target_provider(
    candidate: SkillAction, decision_base: Pose3D
) -> Callable[[Observation], np.ndarray] | None:
    """Keep the selected DESCEND contact point stationary in world coordinates."""
    if candidate.skill is not Skill.DESCEND or candidate.target_base is None:
        return None
    target_world = compose(decision_base, Pose3D(candidate.target_base, (0.0, 0.0, 0.0, 1.0)))

    def current_target(current: Observation) -> np.ndarray:
        base = current.robot.base_pose_world
        if base is None:
            raise ValueError("World-anchored DESCEND requires a current base pose.")
        return compose(_inverse_pose(base), target_world).position.as_array()

    return current_target


def _can_tilt_deg(pose: Pose3D) -> float:
    x, y, _, _ = pose.orientation
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))


def _verify_pose(initial: Pose3D, current: Pose3D, home_reached: bool) -> dict:
    return final_can_outcome(
        initial,
        current,
        place_world_m=SETTINGS.place_world,
        distance_tolerance_m=SETTINGS.place_tolerance_m,
        height_tolerance_m=SETTINGS.can_place_z_tolerance_m,
        tilt_limit_deg=SETTINGS.can_tilt_limit_deg,
        home_reached=home_reached,
        failure_state=None,
        failure_reason=None,
    )


def _at_home(observation: Observation, home: dict[str, float]) -> bool:
    return all(
        abs(observation.robot.joint_pos[name] - target) <= HOME_VERIFICATION_TOLERANCE_RAD
        for name, target in home.items()
    )


def run_learned_smoke(
    out: Path,
    model_path: Path,
    webots: str | None,
    *,
    localizer_path: Path | None = None,
    context: str = "smoke",
    max_decisions: int = 6,
    scene_index: int = 0,
    trace_attachment: bool = False,
) -> dict:
    """Run bounded receding-horizon decisions with scoped predictive vetoes."""
    if scene_index not in (0, 1, 2):
        raise ValueError("Choose one of the three approved TRAIN diagnostic scenes")
    return _run_train_episode(
        out,
        model_path,
        webots,
        build_episode_plan("train", 0, n=3)[scene_index],
        localizer_path=localizer_path,
        context=context,
        max_decisions=max_decisions,
        trace_attachment=trace_attachment,
    )


def _run_train_episode(
    out: Path,
    model_path: Path,
    webots: str | None,
    entry: EvalEpisode,
    *,
    localizer_path: Path | None = None,
    context: str,
    max_decisions: int,
    trace_attachment: bool = False,
) -> dict:
    if not 1 <= max_decisions <= MAX_DECISIONS:
        raise ValueError(f"Bounded diagnostic requires 1–{MAX_DECISIONS} decisions")
    model_bytes = model_path.read_bytes()
    artifact = json.loads(model_bytes)
    localize = None
    if localizer_path is not None:
        from vlarobot.execution.skill_vision import DinoCanLocalizer

        localize = DinoCanLocalizer(localizer_path)
    if artifact["identity"] != "v4-initial-empirical-nominal-no-context":
        raise ValueError("expected the initial empirical no-context smoke model")
    if context not in {"smoke", "matched-none", "predicted", "shuffled", "controlled"}:
        raise ValueError("unknown utility context mode")
    uses_context = context in {"predicted", "shuffled", "controlled"}
    weights = artifact
    if context != "smoke":
        if artifact.get("forecast_profile") != FORECAST_PROFILE:
            raise ValueError(
                "Refit the matched utility model for the current LIFT forecast profile"
            )
        matched = artifact["measured_only_forecast_comparison"]
        weights = matched["context_model" if uses_context else "matched_no_context_model"]
    model = UtilityModel(
        uses_context,
        np.asarray(weights["mean"]),
        np.asarray(weights["scale"]),
        np.asarray(weights["coefficients"]),
        weights["intercept"],
    )
    gate = RiskGate(
        weights=(1.0, 0.0, 0.0, 0.0),
        maximize=True,
        required_constraints=("proxy",),
        inactive_components=(1, 2, 3),
    )
    kinematics = corrected_kinematics()
    out.mkdir(parents=True, exist_ok=False)
    with launch_webots_session(
        webots=webots,
        trace_dir=out,
        headless=True,
        extra_env=v4_simulator_environment(),
    ) as session:
        backend = session.client
        obs = backend.reset(entry.scene, entry.seed)
        require_v4_registration(obs)
        floor = transit_floor_m()
        start_sim_time = obs.t
        last_skill = None
        no_progress = 0
        home = obs.robot.joint_pos.copy()
        initial = backend.get_ground_truth().object_poses["CAN"]
        write_json(
            out / "reset-observation.json",
            {
                "tool_base": asdict(obs.robot.ee_pose),
                "joint_pos_rad": home,
                "base_world": asdict(obs.robot.base_pose_world)
                if obs.robot.base_pose_world is not None
                else None,
                "gripper_opening_m": obs.robot.gripper_opening,
                "can_world": asdict(initial),
                "reset_fingerprint": obs.robot.diagnostics.get("reset_fingerprint"),
                "urdf_registration_sha256": CORRECTED_REGISTRATION_SHA256,
                "urdf_registration": CORRECTED_REGISTRATION_RELATIVE.as_posix(),
            },
        )
        decisions = []
        stop_reason = "decision budget"
        best_approach_gap = None
        attachment_offset = None
        observed_release = False
        attachment_reference_time = None
        attachment_trace_active = False
        for index in range(max_decisions):
            truth = backend.get_ground_truth()
            base = obs.robot.base_pose_world
            if base is None:
                raise ValueError("missing oracle base transform")
            oracle_can = compose(_inverse_pose(base), truth.object_poses["CAN"])
            can = oracle_can
            if localize is not None:
                can = Pose3D(Vec3(*map(float, localize(obs.rgb))), (0.0, 0.0, 0.0, 1.0))
            state = WorldState(
                SceneState([ObjectState("CAN", "can", can, Vec3(0, 0, 0), 1.0)]), obs.robot
            )
            executor = SkillExecutor(entry.seed, obs, kinematics=copy(kinematics))
            measured_rise = truth.object_poses["CAN"].position.z - initial.position.z
            candidates = generate_candidates(
                executor,
                backend,
                obs,
                state,
                can_rise_m=measured_rise,
                measured_can_base=oracle_can,
                attachment_offset=attachment_offset,
            )
            origin = compose(base, obs.robot.ee_pose).position.as_array()
            clearance = float(origin[2] - floor)
            attached_before = _attached(obs, truth, attachment_offset)
            if clearance < 0:
                candidates = tuple(c for c in candidates if c.skill is not Skill.TRANSFER)
                if attached_before and measured_rise >= LIFT_MIN:
                    recovery = _clearance_target(obs, floor)
                    if recovery is not None:
                        candidates += (recovery,)
            home_reached = _at_home(obs, home)
            placement = _verify_pose(initial, truth.object_poses["CAN"], home_reached)
            placed_and_released = (
                observed_release
                and obs.robot.gripper_opening >= GRIPPER_OPEN - 0.002
                and all(
                    placement[key] for key in ("place_distance_ok", "can_height_ok", "can_tilt_ok")
                )
            )
            forecasts = (
                [
                    forecast_candidate(state, candidate).trajectory
                    if candidate.skill in EMPIRICAL_SKILLS
                    else None
                    for candidate in candidates
                ]
                if context != "smoke"
                else []
            )
            # HOME has exact joint forecasts and no empirical labels in this fit.
            if placed_and_released and not home_reached:
                candidates += (
                    SkillAction(
                        Skill.HOME, home_joints=tuple((name, home[name]) for name in ARM_JOINTS)
                    ),
                )
            rehearsals = []
            for candidate_index, candidate in enumerate(candidates):
                checks = []
                audited_waypoints: list[Trajectory] = []
                recoverable = _waypoint_retry_eligible(
                    candidate.skill, obs.robot.gripper_opening, measured_rise, attached_before
                )
                nominal = forecasts[candidate_index] if candidate_index < len(forecasts) else None
                retry_waypoints = (
                    recoverable
                    and nominal is not None
                    and nominal.hard_reasons == ("ik-joint-safety-veto",)
                )
                rehearsal = _PreviewBackend(obs, truth)
                preview = SkillExecutor(entry.seed, obs, kinematics=copy(kinematics))
                predicted = preview.run_skill(
                    rehearsal,
                    obs,
                    candidate,
                    target_provider=_descend_target_provider(candidate, base),
                    audit=command_proxy(
                        preview.monitor,
                        candidate.skill,
                        checks.append,
                        record_accepted_forecast=audited_waypoints.append
                        if retry_waypoints
                        else None,
                        clearance_origin_world=origin
                        if candidate.skill is Skill.CLEARANCE_LIFT
                        else None,
                    ),
                )
                safe = predicted.settled and bool(checks) and not predicted.vetoes
                forecast, original_veto = _waypoint_forecast(
                    nominal,
                    audited_waypoints,
                    preflight_passed=safe and len(audited_waypoints) == len(predicted.dispatched),
                )
                if forecast is not None:
                    safe = (
                        safe
                        and len(forecast.states) > 1
                        and set(forecast.hard_reasons) <= {"unverified-arm-sweep"}
                    )
                rehearsals.append((predicted, checks, safe, forecast, original_veto))
            futures = {
                i: forecast.states[-1]
                for i, (_, _, _, forecast, _) in enumerate(rehearsals)
                if forecast
            }
            if context == "shuffled" and len(futures) > 1:
                shift = int(np.random.default_rng(entry.seed + index).integers(1, len(futures)))
                values = list(futures.values())
                futures = dict(zip(futures, values[shift:] + values[:shift], strict=True))
            rows, assessments = [], []
            for candidate_index, candidate in enumerate(candidates):
                predicted, checks, safe, forecast, original_veto = rehearsals[candidate_index]
                future = None
                if uses_context and forecast is not None:
                    future = state if context == "controlled" else futures[candidate_index]
                raw_score = (
                    None
                    if candidate.skill not in EMPIRICAL_SKILLS
                    else model.score(state, candidate, future)
                )
                score = (
                    0.0
                    if raw_score is None
                    else approach_progress_score(
                        raw_score, candidate, can.position, best_approach_gap
                    )
                )
                score = release_progress_score(score, candidate, truth.object_poses["CAN"].position)
                score = close_progress_score(
                    score,
                    candidate,
                    obs.robot.gripper_opening,
                    any(
                        option.skill in (Skill.LIFT, Skill.TRANSFER, Skill.LOWER, Skill.RELEASE)
                        for option in candidates
                    ),
                )
                score_source = "empirical-utility"
                if candidate.skill is Skill.CLEARANCE_LIFT:
                    score_source = "rule-based-clearance-recovery"
                    score = 1.0
                if placed_and_released:
                    score_source = "measured-completion-objective"
                    if candidate.skill is Skill.HOME:
                        score = float(_at_home(predicted.observation, home))
                    elif candidate.skill is Skill.RETREAT and not home_reached:
                        score = min(0.5, max(0.0, score))
                    else:
                        score = min(-1.0, score)
                assessments.append(
                    CandidateAssessment((("proxy", safe),), (score, None, None, None))
                )
                rows.append(
                    {
                        "action": asdict(candidate),
                        "score": score,
                        "raw_model_score": raw_score,
                        "score_source": score_source,
                        "endpoint_forecast_veto": original_veto,
                        "forecast_source": "audited-joint-waypoints"
                        if original_veto is not None
                        else "nominal"
                        if forecast is not None
                        else None,
                        "strict_forecast_reasons": None
                        if forecast is None
                        else forecast.hard_reasons,
                        "analytic_forecast_tool_base": None
                        if forecast is None
                        else asdict(forecast.states[-1].robot.ee_pose.position),
                        "utility_context_tool_base": None
                        if future is None
                        else asdict(future.robot.ee_pose.position),
                        "proxy_pass": safe,
                        "predicted_tool_base": asdict(predicted.observation.robot.ee_pose.position),
                        "predicted_gripper_opening_m": predicted.observation.robot.gripper_opening,
                        "planned_commands": [asdict(command) for command in predicted.dispatched],
                        "failure": predicted.failure_reason,
                        "audits": [asdict(check) for check in checks],
                    }
                )
            termination_score = 1.0 if placed_and_released and home_reached else 0.0
            assessments.append(
                CandidateAssessment((("proxy", True),), (termination_score, None, None, None))
            )
            rows.append({"action": "terminate", "score": termination_score, "proxy_pass": True})
            decision = gate.select(assessments)
            record = {
                "index": index,
                "joint_pos_rad": obs.robot.joint_pos,
                "base_pose_world": asdict(base),
                "placed_and_released": placed_and_released,
                "home_reached": home_reached,
                "transit_floor_world_m": floor,
                "transit_clearance_m": clearance,
                "current_attachment_valid": attached_before,
                "causal_best_approach_gap_m": best_approach_gap,
                "observed_attachment_finger_m": (
                    None if attachment_offset is None else attachment_offset.tolist()
                ),
                "can_estimate_base_m": asdict(can.position),
                "localization_error_m": None
                if localize is None
                else float(
                    np.linalg.norm(can.position.as_array() - oracle_can.position.as_array())
                ),
                "carrying_candidates": [
                    c.skill.value
                    for c in candidates
                    if c.skill in (Skill.LIFT, Skill.TRANSFER, Skill.LOWER, Skill.RELEASE)
                ],
                "measured_gripper_opening_m": obs.robot.gripper_opening,
                "measured_holding": obs.robot.gripper_holding,
                "measured_can_rise_m": measured_rise,
                "candidates": rows,
                "decision": asdict(decision),
                "feasible_skill_count": len(
                    {
                        candidate.skill
                        for candidate, row in zip(candidates, rows[:-1], strict=True)
                        if row["proxy_pass"]
                    }
                ),
            }
            decisions.append(record)
            write_json(out / f"decision-{index:02d}.json", record)
            if decision.selected_index is None or decision.selected_index == len(candidates):
                stop_reason = "termination selected"
                break
            candidate = candidates[decision.selected_index]
            live_audits = []
            recovery_selected = candidate.skill is Skill.CLEARANCE_LIFT
            audit = command_proxy(
                executor.monitor,
                candidate.skill,
                live_audits.append,
                clearance_origin_world=origin if recovery_selected else None,
            )

            def checked_audit(
                action: Action,
                current: Observation,
                measured: GroundTruth,
                terminal: bool,
                *,
                require_grasp: bool = recovery_selected,
                check_descend_tilt: bool = candidate.skill is Skill.DESCEND,
                offset: np.ndarray | None = attachment_offset,
                check: CommandAudit = audit,
            ) -> ApplyResult:
                if (
                    check_descend_tilt
                    and _can_tilt_deg(measured.object_poses["CAN"]) >= SETTINGS.can_tilt_limit_deg
                ):
                    return ApplyResult(False, "CAN exceeded tilt limit during DESCEND")
                if require_grasp and not _attached(current, measured, offset):
                    return ApplyResult(False, "clearance recovery lost measured grasp")
                return check(action, current, measured, terminal)

            attachment_trace_active |= trace_attachment and candidate.skill is Skill.CLOSE
            trace_path = out / f"attachment-{index:02d}.jsonl"
            planned_z = []
            if attachment_trace_active:
                planned_z = [
                    base.position.z
                    + rotate(np.asarray(base.orientation), point.as_array())[2]
                    - floor
                    for check in rehearsals[decision.selected_index][1]
                    for point in check.predicted_tool_base_m
                ]

            def log_attachment(
                current: Observation,
                measured: GroundTruth,
                event: str = "step",
                *,
                offset: np.ndarray | None = attachment_offset,
                reference_time: float | None = attachment_reference_time,
                path: Path = trace_path,
                skill: Skill = candidate.skill,
                decision_index: int = index,
                planned_clearances: list[float] = planned_z,
                audits=live_audits,
            ) -> None:
                sample = _attachment_sample(current, measured, offset, floor)
                sample.update(
                    event=event,
                    skill=skill.value,
                    decision=decision_index,
                    attachment_reference_sim_time_s=reference_time,
                    planned_clearance_min_m=min(planned_clearances, default=None),
                    planned_clearance_endpoint_m=planned_clearances[-1]
                    if planned_clearances
                    else None,
                    commands_audited=len(audits),
                )
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(sample) + "\n")

            if attachment_trace_active:
                log_attachment(obs, truth, "before")
            actual = executor.run_skill(
                backend,
                obs,
                candidate,
                audit=checked_audit,
                target_provider=_descend_target_provider(candidate, base),
                step_observer=log_attachment if attachment_trace_active else None,
                remaining_ticks=MAX_SIMULATOR_TICKS
                - round((obs.t - start_sim_time) * 1000 / TIME_STEP),
            )
            obs_before = obs
            tool_before = obs.robot.ee_pose.position
            obs = actual.observation
            after_truth = backend.get_ground_truth()
            pose_after = after_truth.object_poses["CAN"]
            if attachment_trace_active:
                log_attachment(obs, after_truth, "after")
            recovery_verified = None
            if recovery_selected:
                after_base = obs.robot.base_pose_world
                endpoint = (
                    compose(after_base, obs.robot.ee_pose).position.as_array()
                    if after_base is not None
                    else np.full(3, np.nan)
                )
                grasp_retained = _attached(obs, after_truth, attachment_offset)
                recovery_verified = (
                    actual.settled
                    and grasp_retained
                    and clearance_path_passes(np.array((origin, endpoint)), origin, floor, True)
                )
            if actual.settled and candidate.skill in (Skill.OPEN, Skill.RELEASE):
                observed_release = True
            elif candidate.skill is Skill.CLOSE:
                observed_release = False
            if actual.settled:
                new_attachment = measured_attachment(
                    obs_before,
                    obs,
                    truth.object_poses["CAN"].position,
                    pose_after.position,
                    previous_offset=attachment_offset,
                )
                if new_attachment is not None:
                    attachment_offset = new_attachment
                    attachment_reference_time = obs.t
                    if attachment_trace_active:
                        log_attachment(
                            obs,
                            after_truth,
                            "reference_captured",
                            offset=attachment_offset,
                            reference_time=attachment_reference_time,
                        )
                if obs.robot.gripper_opening >= GRIPPER_OPEN - 0.002:
                    attachment_offset = None
                    attachment_reference_time = None
            if candidate.skill is Skill.APPROACH and obs.robot.base_pose_world is not None:
                can_after_base = compose(_inverse_pose(obs.robot.base_pose_world), pose_after)
                gap = float(
                    np.linalg.norm(
                        (
                            obs.robot.ee_pose.position.as_array()
                            - can_after_base.position.as_array()
                        )[:2]
                    )
                )
                can_shift = np.linalg.norm(
                    pose_after.position.as_array() - truth.object_poses["CAN"].position.as_array()
                )
                if best_approach_gap is None or can_shift >= CLOSE_ALIGN_TOL:
                    best_approach_gap = gap
                else:
                    best_approach_gap = min(gap, best_approach_gap)
            else:
                best_approach_gap = None
            tilt_deg = _can_tilt_deg(pose_after)
            executed_ticks = round((obs.t - start_sim_time) * 1000 / TIME_STEP)
            no_progress_move = (
                np.linalg.norm(obs.robot.ee_pose.position.as_array() - tool_before.as_array())
                < 0.002
                and np.linalg.norm(
                    pose_after.position.as_array() - truth.object_poses["CAN"].position.as_array()
                )
                < 0.002
                and abs(obs.robot.gripper_opening - obs_before.robot.gripper_opening) < 0.001
            )
            no_progress = (
                (no_progress + 1 if last_skill is candidate.skill else 1) if no_progress_move else 0
            )
            last_skill = candidate.skill
            record["actual"] = {
                "episode_ticks": executed_ticks,
                "remaining_ticks": MAX_SIMULATOR_TICKS - executed_ticks,
                "consecutive_no_progress": no_progress,
                "settled": actual.settled,
                "can_rise_m": actual.can_rise_m,
                "can_tilt_deg": tilt_deg,
                "tool_before_base_m": asdict(tool_before),
                "tool_after_base_m": asdict(obs.robot.ee_pose.position),
                "can_before_world_m": asdict(truth.object_poses["CAN"].position),
                "can_after_world_m": asdict(pose_after.position),
                "gripper_opening_m": obs.robot.gripper_opening,
                "commands": [asdict(command) for command in actual.dispatched],
                "failure": actual.failure_reason,
                "vetoes": actual.vetoes,
                "audits": [asdict(audit) for audit in live_audits],
            }
            if recovery_selected:
                record["actual"]["recovery_verified"] = recovery_verified
                record["actual"]["grasp_retained"] = grasp_retained
                record["actual"]["transit_clearance_after_m"] = float(endpoint[2] - floor)
            if candidate.skill is Skill.HOME:
                record["actual"]["home_reached"] = _at_home(obs, home)
                record["actual"]["joint_after_rad"] = obs.robot.joint_pos.copy()
            write_json(out / f"decision-{index:02d}.json", record)
            if executed_ticks >= MAX_SIMULATOR_TICKS:
                stop_reason = "simulator tick budget"
                break
            if recovery_verified is False:
                stop_reason = "clearance recovery did not verify"
                break
            if not actual.settled or tilt_deg >= SETTINGS.can_tilt_limit_deg:
                stop_reason = "skill failed" if not actual.settled else "CAN exceeded tilt limit"
                break
            if no_progress >= MAX_REPEATED_NO_PROGRESS:
                stop_reason = "repeated no progress"
                break
        final = backend.get_ground_truth().object_poses["CAN"]
        verification = _verify_pose(initial, final, _at_home(obs, home))
        result = {
            "split": "train",
            "scene": entry.scene.name,
            "seed": entry.seed,
            "mode": "oracle-assisted" if localize is None else "visual-can-oracle-safety",
            "utility_context": context,
            "stop_reason": stop_reason,
            "decision_budget": max_decisions,
            "budget_policy": BUDGET_POLICY,
            "descend_trajectory_policy": DESCEND_TRAJECTORY_POLICY,
            "simulator_ticks": round((obs.t - start_sim_time) * 1000 / TIME_STEP),
            "simulator_tick_budget": MAX_SIMULATOR_TICKS,
            "attachment_trace": trace_attachment,
            "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
            "profile": PROFILE_ID,
            "urdf_registration_sha256": CORRECTED_REGISTRATION_SHA256,
            "waypoint_forecast_policy": WAYPOINT_FORECAST_POLICY,
            "clearance_policy": CLEARANCE_POLICY,
            "attachment_frame": ATTACHMENT_FRAME,
            "urdf_registration": CORRECTED_REGISTRATION_RELATIVE.as_posix(),
            "privileged_inputs": [
                "CAN pose for grasp and release safety, completion scoring and verification",
                "HAM/APP poses for proxy",
                "world base transform",
                *([] if localize is not None else ["CAN pose for skill generation and utility"]),
            ],
            "instruction": "Pick up the can and place it at the target location.",
            "language_dependence": "unmeasured; fixed configured destination",
            "decisions": len(decisions),
            "home_reference_rad": home,
            "home_tolerance_rad": HOME_VERIFICATION_TOLERANCE_RAD,
            "object_placement_passed": all(
                verification[key] for key in ("place_distance_ok", "can_height_ok", "can_tilt_ok")
            ),
            "verified_termination": stop_reason == "termination selected"
            and verification["success"],
            "verification": verification,
        }
        write_json(out / "learned-summary.json", result)
    return result


def run_matched_clear(
    out: Path, model: Path, webots: str | None, *, max_decisions: int = 16
) -> dict:
    """Freeze model bytes once and run all four matched clear TRAIN conditions."""
    out.mkdir(parents=True, exist_ok=False)
    frozen = out / "frozen-model.json"
    frozen.write_bytes(model.read_bytes())
    trials = {}
    for context in ("matched-none", "predicted", "shuffled", "controlled"):
        try:
            trials[context] = run_learned_smoke(
                out / context, frozen, webots, context=context, max_decisions=max_decisions
            )
        except Exception as error:
            trials[context] = {"error": str(error)}
        write_json(out / "matched-progress.json", trials)
    return trials


def run_train_admission(
    out: Path, model: Path, webots: str | None, *, verified_clear: Path
) -> dict:
    """Run the frozen 24 TRAIN trials only after verified predicted-context termination."""
    prerequisite = json.loads(verified_clear.read_bytes())
    model_bytes = model.read_bytes()
    model_sha = hashlib.sha256(model_bytes).hexdigest()
    plan = build_episode_plan("train", 0)
    expected = {
        "split": "train",
        "scene": plan[0].scene.name,
        "seed": plan[0].seed,
        "mode": "oracle-assisted",
        "utility_context": "predicted",
        "profile": PROFILE_ID,
        "urdf_registration_sha256": CORRECTED_REGISTRATION_SHA256,
        "waypoint_forecast_policy": WAYPOINT_FORECAST_POLICY,
        "clearance_policy": CLEARANCE_POLICY,
        "attachment_frame": ATTACHMENT_FRAME,
        "budget_policy": BUDGET_POLICY,
        "descend_trajectory_policy": DESCEND_TRAJECTORY_POLICY,
        "urdf_registration": CORRECTED_REGISTRATION_RELATIVE.as_posix(),
        "model_sha256": model_sha,
        "home_tolerance_rad": HOME_VERIFICATION_TOLERANCE_RAD,
        "stop_reason": "termination selected",
    }
    if any(prerequisite.get(key) != value for key, value in expected.items()) or not all(
        prerequisite.get("verification", {}).get(key) is True
        for key in ("success", "home_reached", "place_distance_ok", "can_height_ok", "can_tilt_ok")
    ):
        raise ValueError(
            "Admission requires independently verified completion by the frozen policy."
        )
    budget = prerequisite["decision_budget"]
    if not 1 <= budget <= MAX_DECISIONS or len(plan) != 24:
        raise ValueError("Admission requires the unchanged diagnostic budget and 24 TRAIN trials.")

    out.mkdir(parents=True, exist_ok=False)
    frozen = out / "frozen-model.json"
    frozen.write_bytes(model_bytes)
    write_json(out / "verified-clear.json", prerequisite)
    source = Path(__file__).resolve().parent
    runtime_modules = ("skill_live.py", "skill_proxy.py", "skill_selection.py", "skills.py")
    runtime_hashes = {
        name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in runtime_modules
    }
    write_json(
        out / "admission-plan.json",
        {
            **expected,
            "decision_budget": budget,
            "minimum_successes": 10,
            "runtime_module_sha256": runtime_hashes,
            "plan": [
                {"index": item.index, "scene": item.scene.name, "seed": item.seed} for item in plan
            ],
        },
    )

    def run(entry: EvalEpisode) -> dict:
        folder = out / f"episode-{entry.index:02d}"
        row = {"index": entry.index, "scene": entry.scene.name, "seed": entry.seed}
        try:
            return row | _run_train_episode(
                folder, frozen, webots, entry, context="predicted", max_decisions=budget
            )
        except Exception as error:
            return row | {"execution_error": str(error)}

    report = {"split": "train", "threshold": 10, "total": 24, "episodes": []}
    with ThreadPoolExecutor(max_workers=3) as workers:
        for row in workers.map(run, plan):
            report["episodes"].append(row)
            write_json(out / "admission-progress.json", report)
    measured = [row for row in report["episodes"] if "verification" in row]
    successes = sum(row["verification"]["success"] for row in measured)
    complete = len(measured) == 24
    report.update(
        measured=len(measured),
        successes=successes,
        wilson_95=wilson_interval(successes, 24) if complete else None,
        passed=successes >= 10 if complete else None,
    )
    write_json(out / "admission-summary.json", report)
    return report
