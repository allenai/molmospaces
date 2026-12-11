import mujoco as mj
import numpy as np
import numpy.typing as npt

from .linalg_utils import inverse_homogeneous_matrix, transform_to_twist

FloatArray = npt.NDArray[np.float64]


def get_pose_diff_pq(
    pos_a: FloatArray, quat_a: FloatArray, pos_b: FloatArray, quat_b: FloatArray
) -> FloatArray:
    diff = np.zeros(6, dtype=np.float64)
    error_pos = diff[:3]
    error_ori = diff[3:]

    error_pos[:] = pos_a - pos_b

    error_quat = np.empty_like(quat_b)
    quat_b_conj = np.empty_like(quat_b)
    mj.mju_negQuat(quat_b_conj, quat_b)
    mj.mju_mulQuat(error_quat, quat_a, quat_b_conj)
    mj.mju_quat2Vel(error_ori, error_quat, 1.0)

    return diff


def get_pose_diff_tf(mat44_a: FloatArray, mat44_b: FloatArray) -> FloatArray:
    error_tf = inverse_homogeneous_matrix(mat44_b) @ mat44_a
    twist_lin, twist_ang = transform_to_twist(error_tf)
    diff = np.concatenate((mat44_b[:3, :3] @ twist_lin, mat44_b[:3, :3] @ twist_ang))

    return diff
