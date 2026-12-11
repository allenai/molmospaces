import json
import os
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from molmo_spaces import MOLMO_SPACES_PACKAGED_ASSETS_DIR
from molmo_spaces.configs.robot_configs import RobotConfigRegistry
from molmo_spaces.renderer.opengl_rendering import MjOpenGLRenderer
from molmo_spaces.robots.robot_views.abstract import GripperGroup
from molmo_spaces.tests.utils import push_kinematics_results_to_wandb
from molmo_spaces.utils.spatial import get_pose_diff_pq

TEST_OUTPUT_DIR = Path(__file__).parent / "test_output" / "robot_kinematics"
SCENE_EMPTY_XML = MOLMO_SPACES_PACKAGED_ASSETS_DIR / "scene_empty.xml"
MOCAP_TARGET_NAME = "target"
P2P_TIME = 2.0  # make the robot reach the target in 2 seconds
TEST_TIME = 4.0  # wait 3 seconds until the check for the target pose

TOLERANCE_POS = 0.04
TOLERANCE_ORIENTATION = 0.10

# NOTE(wilbert): bc of the overshooting due to linear interpolation (which we also do in datagen
# when using twists), we might need to use cubic splines and also take into account velocity profiles


@dataclass
class EEPoseTarget:
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]


IK_EXPECTED_TARGET_POSES: dict[str, list[EEPoseTarget]] = {
    "franka_droid": [
        EEPoseTarget(
            pos=(0.30689975, 0.0, 1.01525349),
            quat=(3.38813179e-21, 9.99999999e-01, -5.55111512e-17, -5.00000000e-05),
        ),
        EEPoseTarget(
            pos=(0.30689975, 0.0, 1.01525349),
            quat=(0.1141693, 0.92954569, 0.31711623, 0.14949073),
        ),
        EEPoseTarget(
            pos=(0.3942689, 0.2255375, 1.04659905),
            quat=(0.10184089, 0.96730362, 0.21703131, 0.08276206),
        ),
        EEPoseTarget(
            pos=(0.40533373, 0.25410062, 0.83033345),
            quat=(0.10184089, 0.96730362, 0.21703131, 0.08276206),
        ),
        EEPoseTarget(
            pos=(0.40533373, 0.25410062, 0.83033345),
            quat=(0.05261382, 0.99842468, -0.01700553, -0.00952642),
        ),
    ],
    "i2rt_yam": [
        EEPoseTarget(
            pos=(0.3748908, 0.01697168, 1.11687919),
            quat=(0.74063693, -0.03706274, 0.67004404, 0.03353015),
        ),
        EEPoseTarget(
            pos=(0.3748908, 0.01697168, 1.11687919),
            quat=(0.7034105, 0.12482106, 0.69611429, -0.07112152),
        ),
        EEPoseTarget(
            pos=(0.44485682, 0.18464118, 1.14802485),
            quat=(0.74063693, -0.03706274, 0.67004404, 0.03353015),
        ),
        EEPoseTarget(
            pos=(0.44485682, 0.18464118, 1.14802485),
            quat=(0.72645188, 0.07409245, 0.67875244, -0.07793008),
        ),
        EEPoseTarget(
            pos=(0.30066375, -0.22274855, 1.04876184),
            quat=(0.63457999, 0.02734253, 0.77073165, 0.05033238),
        ),
        EEPoseTarget(
            pos=(0.30354816, -0.19264539, 0.9463995),
            quat=(0.60795093, 0.14028884, 0.78089184, -0.03037511),
        ),
        EEPoseTarget(
            pos=(0.3224719, 0.00485227, 0.82015208),
            quat=(0.61265992, 0.04832808, 0.78732841, 0.04925647),
        ),
    ],
}


@pytest.mark.parametrize(
    ["robot_id"],
    [
        ("franka_droid",),
        ("i2rt_yam",),
    ],
)
def test_robot_ik(ik_hold: bool, robot_id: str):
    if robot_id not in IK_EXPECTED_TARGET_POSES:
        return

    if robot_id not in RobotConfigRegistry.configs:
        return

    target_poses = IK_EXPECTED_TARGET_POSES[robot_id]

    robot_config = RobotConfigRegistry.configs[robot_id]()  # ty: ignore
    if action_noise_config := robot_config.action_noise_config:
        action_noise_config.enabled = False

    robot_cls = robot_config.robot_cls
    assert robot_cls, f"Robot class from config of robot '{robot_id}' not defined"

    results_folder = TEST_OUTPUT_DIR / robot_id
    results_folder.mkdir(exist_ok=True, parents=True)

    video_filepath = results_folder / "vid_ik_test.mp4"
    # Lazy import: ffmpegcv raises at import time if the ffmpeg binary is missing,
    # which would break module-import smoke tests on runners without ffmpeg.
    import ffmpegcv

    writer = ffmpegcv.VideoWriter(video_filepath.as_posix(), pix_fmt="rgb24", fps=60)

    results_jsonfile = results_folder / "results.json"
    results_json = {}
    if results_jsonfile.is_file():
        with open(results_jsonfile) as fhandle:
            results_json = json.load(fhandle)

    spec = mj.MjSpec.from_file(SCENE_EMPTY_XML.as_posix())

    body_target = spec.worldbody.add_body(
        name=MOCAP_TARGET_NAME,
        pos=(0.5, 0.0, 0.6),
        quat=(0.0, 1.0, 0.0, 0.0),
        mocap=True,
    )
    body_target.add_geom(
        type=mj.mjtGeom.mjGEOM_BOX,
        size=(0.05, 0.05, 0.05),
        contype=0,
        conaffinity=0,
        rgba=(0.6, 0.3, 0.3, 0.5),
    )
    body_target.add_site(
        type=mj.mjtGeom.mjGEOM_SPHERE,
        size=(0.01,),
        rgba=(0.0, 0.0, 1.0, 1.0),
        group=1,
    )

    robot_cls.add_robot_to_scene(
        robot_config,
        spec,
        prefix=robot_config.robot_namespace,
        pos=[0.0, 0.0, 0.0],
        quat=[1.0, 0.0, 0.0, 0.0],
    )

    model: mj.MjModel = spec.compile()
    data = mj.MjData(model)

    renderer = MjOpenGLRenderer(model, width=800, height=600)

    mj.mj_forward(model, data)

    robot = robot_cls(data, robot_config)
    robot_view = robot.robot_view

    robot_init_qpos = {key: np.array(val) for key, val in robot_config.init_qpos.items()}
    robot_view.set_qpos_dict(robot_init_qpos)

    mj.mj_forward(model, data)

    gripper_movegroup_id = robot_view.get_gripper_movegroup_ids()[0]
    gripper_movegroup: GripperGroup = robot_view.get_gripper(gripper_movegroup_id)

    target_body_id = model.body(MOCAP_TARGET_NAME).mocapid[0].item()

    N_STEPS = int(TEST_TIME / model.opt.timestep)

    reached_targets: list[bool] = [False for _ in range(len(target_poses))]
    targets_errors: list[tuple[float, float]] = [(-1.0, -1.0) for _ in range(len(target_poses))]
    for i_target, ee_target in enumerate(target_poses):
        mj.mj_resetData(model, data)

        robot_view.set_qpos_dict(robot_init_qpos)
        data.mocap_pos[target_body_id] = ee_target.pos
        data.mocap_quat[target_body_id] = ee_target.quat
        mj.mj_forward(model, data)

        gripper_to_robot_init_pose = gripper_movegroup.leaf_frame_to_robot
        robot_to_world_init_pose = robot_view.base.pose
        ee_init_pose = robot_to_world_init_pose @ gripper_to_robot_init_pose
        ee_init_pos = ee_init_pose[:3, 3]
        ee_init_quat = R.from_matrix(ee_init_pose[:3, :3]).as_quat(scalar_first=True)

        ee_end_pos = np.array(ee_target.pos)
        ee_end_quat = np.array(ee_target.quat)

        times = (0.0, 1.0)
        rotations = R.from_quat([ee_init_quat, ee_end_quat], scalar_first=True)

        slerp = Slerp(times=times, rotations=rotations)

        step_count = 0

        while step_count < N_STEPS:
            t_interp = np.clip(data.time / P2P_TIME, 0.0, 1.0)
            ee_curr_pos = (1.0 - t_interp) * ee_init_pos + t_interp * ee_end_pos
            ee_curr_quat = slerp(times=(t_interp,))

            # target_mat44 = np.eye(4)
            # target_mat44[:3, 3] = ee_target.pos
            # target_mat44[:3, :3] = R.from_quat(ee_target.quat, scalar_first=True).as_matrix()

            target_mat44 = np.eye(4)
            target_mat44[:3, 3] = ee_curr_pos
            target_mat44[:3, :3] = ee_curr_quat.as_matrix()

            ik_res = robot.kinematics.ik(
                gripper_movegroup_id,
                target_mat44,
                unlocked_move_group_ids=None,
                q0=robot_view.get_qpos_dict(),
                base_pose=robot_view.base.pose,
                rel_to_base=False,
            )

            if ik_res:
                qpos_dict = {key: val.tolist() for key, val in ik_res.items()}
                qpos_dict.pop(gripper_movegroup_id)
                robot.update_control(qpos_dict)
                robot.compute_control()

            t_start = data.time
            while data.time - t_start < 1.0 / 60.0:
                mj.mj_step(model, data)
                step_count += 1

            renderer.update(data)
            pixels = renderer.render()
            writer.write(pixels)

            ee_pose = robot_view.base.pose @ gripper_movegroup.leaf_frame_to_robot

            ee_pos = ee_pose[:3, 3]
            ee_quat = R.from_matrix(ee_pose[:3, :3]).as_quat(scalar_first=True)

            target_pos = np.array(ee_target.pos)
            target_quat = np.array(ee_target.quat)

            error = get_pose_diff_pq(target_pos, target_quat, ee_pos, ee_quat)
            error_pos_mag = np.linalg.norm(error[:3]).item()
            error_ori_mag = np.linalg.norm(error[3:]).item()

            reached_targets[i_target] = (
                error_pos_mag < TOLERANCE_POS and error_ori_mag < TOLERANCE_ORIENTATION
            )

            targets_errors[i_target] = (error_pos_mag, error_ori_mag)

            if not ik_hold and reached_targets[i_target]:
                break

    writer.release()
    renderer.close()

    success = all(reached_targets)

    results_json[robot_id] = {
        "success": success,
        "successes": reached_targets,
        "errors_pos": [error[0] for error in targets_errors],
        "errors_ori": [error[1] for error in targets_errors],
    }

    with open(results_jsonfile, "w") as fhandle:
        json.dump(results_json, fhandle, indent=4)

    assert success, f"Robot {robot_id} didn't reach all points in the path via IK"


@pytest.fixture(scope="module", autouse=True)
def setup_fn(pytestconfig):
    capture_manager = pytestconfig.pluginmanager.getplugin("capturemanager")
    push_wandb = pytestconfig.getoption("--push-wandb")
    if push_wandb and not os.environ.get("WANDB_API_KEY"):
        warnings.warn(
            "--push-wandb was given but WANDB_API_KEY is not set (e.g. PR from a fork); "
            "skipping the wandb push",
            stacklevel=1,
        )
        push_wandb = False

    if TEST_OUTPUT_DIR.is_dir():
        shutil.rmtree(TEST_OUTPUT_DIR, ignore_errors=True)

    yield

    if push_wandb:
        capture_manager.suspend_global_capture(in_=True)

        push_kinematics_results_to_wandb(TEST_OUTPUT_DIR, ["franka_droid", "i2rt_yam"])

        capture_manager.resume_global_capture()

    print("TEST DONE")
