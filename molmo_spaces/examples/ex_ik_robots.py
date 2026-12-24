from dataclasses import dataclass

import mujoco as mj
import mujoco.viewer as mjviewer
import numpy as np
import tyro
from scipy.spatial.transform import Rotation as R

from molmo_spaces import MOLMO_SPACES_PACKAGED_ASSETS_DIR
from molmo_spaces.robots.robot_views.abstract import GripperGroup
from molmo_spaces.utils.spatial import get_pose_diff_pq, get_pose_diff_tf

from .common import ROBOTS_SINGLE_ARMS_INFO, ExampleBaseArgs

SCENE_EMPTY_XML = MOLMO_SPACES_PACKAGED_ASSETS_DIR / "scene_empty.xml"

MOCAP_TARGET_NAME = "target"


@dataclass
class Args(ExampleBaseArgs):
    paused: bool = False
    parallel: bool = False


@dataclass
class SimOptions:
    running: bool = True
    reset: bool = False
    print: bool = False


OPTIONS = SimOptions()


def key_callback(keycode: int) -> None:
    global OPTIONS

    match keycode:
        case 32:  # SPACE == Toggle Pause
            OPTIONS.running = not OPTIONS.running
        case 82:  # R = Reset
            OPTIONS.reset = True
        case 80:  # P = print info
            OPTIONS.print = True


def main() -> int:
    global OPTIONS

    args = tyro.cli(Args)

    if args.robot_id not in ROBOTS_SINGLE_ARMS_INFO:
        return 1

    robot_info = ROBOTS_SINGLE_ARMS_INFO[args.robot_id]
    robot_config = robot_info.config
    if action_noise_config := robot_config.action_noise_config:
        action_noise_config.enabled = False
    robot_cls = robot_config.robot_cls
    robot_view_factory = robot_config.robot_view_factory
    assert robot_cls, f"Robot class from config of robot '{args.robot_id}' not defined"
    assert robot_view_factory, (
        f"Robot view factory from config of robot '{args.robot_id}' not defined"
    )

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
        pos=list(robot_info.init_pos),
        quat=list(robot_info.init_quat),
    )

    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    robot = robot_cls(data, robot_config)
    robot_view = robot.robot_view

    robot_init_qpos = {key: np.array(val) for key, val in robot_config.init_qpos.items()}
    robot_view.set_qpos_dict(robot_init_qpos)

    mj.mj_forward(model, data)

    target_id = model.body(MOCAP_TARGET_NAME).mocapid[0].item()

    def reset_target(gg_id: str) -> None:
        gripper_group = robot_view.get_gripper(gg_id)
        assert isinstance(gripper_group, GripperGroup)

        tcp_pose = gripper_group.leaf_frame_to_world
        data.mocap_pos[target_id] = tcp_pose[:3, 3]
        data.mocap_quat[target_id] = R.from_matrix(tcp_pose[:3, :3]).as_quat(scalar_first=True)

        mj.mj_forward(model, data)

    if args.parallel:
        robot.parallel_kinematics.warmup_ik(4)

    gripper_movegroup_id: str | None = None
    if movegroup_ids := robot_view.get_gripper_movegroup_ids():
        gripper_movegroup_id = movegroup_ids[0]
        reset_target(gripper_movegroup_id)

    OPTIONS.running = not args.paused

    with mjviewer.launch_passive(
        model, data, key_callback=key_callback, show_left_ui=False, show_right_ui=False
    ) as viewer:
        viewer.opt.frame = mj.mjtFrame.mjFRAME_SITE
        while viewer.is_running():
            if OPTIONS.reset:
                mj.mj_resetData(model, data)

                robot_view.set_qpos_dict(robot_init_qpos)
                mj.mj_forward(model, data)

                if gripper_movegroup_id:
                    reset_target(gripper_movegroup_id)

                OPTIONS.reset = False

            if OPTIONS.running:
                if gripper_movegroup_id:
                    # TODO(wilbert): handle multiple arms|grippers (bimanual setups)

                    target_pose = np.eye(4)
                    target_pose[:3, 3] = data.body(MOCAP_TARGET_NAME).xpos
                    target_pose[:3, :3] = data.body(MOCAP_TARGET_NAME).xmat.reshape(3, 3)

                    if args.parallel:
                        ik_res = robot.parallel_kinematics.ik(
                            gripper_movegroup_id,
                            target_pose,
                            None,
                            robot_view.get_qpos_dict(),
                            robot_view.base.pose,
                            rel_to_base=False,
                        )
                    else:
                        ik_res = robot.kinematics.ik(
                            gripper_movegroup_id,
                            target_pose,
                            unlocked_move_group_ids=None,
                            q0=robot_view.get_qpos_dict(),
                            base_pose=robot_view.base.pose,
                            rel_to_base=False,
                        )

                    if ik_res:
                        qpos_dict = {key: val.tolist() for key, val in ik_res.items()}  # ty: ignore
                        qpos_dict.pop(gripper_movegroup_id)
                        robot.update_control(qpos_dict)
                        robot.compute_control()

                t_start = data.time
                while data.time - t_start < 1.0 / 60.0:
                    mj.mj_step(model, data)
            else:
                mj.mj_forward(model, data)

            if OPTIONS.print:
                OPTIONS.print = False
                if gripper_movegroup_id and (
                    gripper_movegroup := robot_view.get_gripper(gripper_movegroup_id)
                ):
                    assert isinstance(gripper_movegroup, GripperGroup)
                    gripper_to_robot_pose = gripper_movegroup.leaf_frame_to_robot
                    robot_to_world_pose = robot_view.base.pose
                    ee_pose = robot_to_world_pose @ gripper_to_robot_pose

                    ee_pos = ee_pose[:3, 3]
                    ee_quat = R.from_matrix(ee_pose[:3, :3]).as_quat(scalar_first=True)

                    target_pos = data.body(MOCAP_TARGET_NAME).xpos
                    target_quat = data.body(MOCAP_TARGET_NAME).xquat

                    error = get_pose_diff_pq(target_pos, target_quat, ee_pos, ee_quat)
                    error_pos_mag = np.linalg.norm(error[:3]).item()
                    error_ori_mag = np.linalg.norm(error[3:]).item()

                    target_pose = np.eye(4)
                    target_pose[:3, 3] = target_pos
                    target_pose[:3, :3] = data.body(MOCAP_TARGET_NAME).xmat.reshape(3, 3)
                    error_2 = get_pose_diff_tf(target_pose, ee_pose)
                    error_pos_mag_2 = np.linalg.norm(error_2[:3]).item()
                    error_ori_mag_2 = np.linalg.norm(error_2[3:]).item()

                    print("-" * 10)

                    print(f"{ee_pos=}")
                    print(f"{ee_quat=}")
                    print(f"{target_pos=}")
                    print(f"{target_quat=}")
                    print(f"{error_pos_mag=}")
                    print(f"{error_ori_mag=}")
                    print(f"{error_pos_mag_2=}")
                    print(f"{error_ori_mag_2=}")

                    print("-" * 10)

            viewer.sync()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
