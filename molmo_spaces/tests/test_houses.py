import json
import shutil
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np
import numpy.typing as npt
import pytest
from p_tqdm import p_uimap
from tqdm import tqdm

from molmo_spaces.molmo_spaces_constants import get_scenes_root
from molmo_spaces.utils.lazy_loading_utils import install_objects_for_scene, install_scene_from_path

TEST_OUTPUT_DIR = Path(__file__).parent / "test_output" / "house_test_stability"
TEST_HOUSES_IDS = list(range(1, 101))
TEST_HOUSES_IDS_ITHOR = list(range(1, 21))
# TEST_HOUSES_IDS = [1, 2, 3]
# TEST_HOUSES_IDS = list(range(1, 11)) + list(range(101, 111))

JOINTS_TO_CHECK = (mj.mjtJoint.mjJNT_HINGE.value, mj.mjtJoint.mjJNT_SLIDE.value)


@dataclass
class Settings:
    timestep: float = 0.002
    """Simulation physics step (in seconds)"""

    settle_time: float = 1.0
    """Time to let the simulation settle before starting to monitor (in seconds)"""

    monitor_time: float = 3.0
    """Time to let the simulation run while monitoring for changes (in seconds)"""

    body_dist_threshold: float = 0.05
    """Threshold used to detect a displacement (in centimeters)"""

    body_jitter_threshold: float = 0.1
    """Maximum amount of cummulative movement (in centimeters) to allow for bodies before flagging as fail"""

    joint_percent_threshold: float = 0.1
    """The maximum percent to allow for joint movements in their range before flagging as fail"""


@dataclass
class BodiesInfo:
    ids: npt.NDArray[np.int64]
    init_pos: npt.NDArray[np.float64]

    bef_pos: npt.NDArray[np.float64]
    aft_pos: npt.NDArray[np.float64]
    cum_dist: npt.NDArray[np.float64]


@dataclass
class JointsInfo:
    ids: npt.NDArray[np.int64]
    qposadr: npt.NDArray[np.int64]
    range_min: npt.NDArray[np.float64]
    range_max: npt.NDArray[np.float64]
    range_diff: npt.NDArray[np.float64]
    init_qpos: npt.NDArray[np.float64]


# def find_objects_within_sites(model: mj.MjModel, data: mj.MjData) -> dict[int, int]:
#     bodies_detected: dict[int, int] = {}
#
#     return bodies_detected


def run_house_stability_check(house_xml: Path, settings: Settings) -> tuple[bool, dict]:
    install_scene_from_path(house_xml.as_posix())
    install_objects_for_scene(house_xml.as_posix(), exclude_thor=True)

    model = mj.MjModel.from_xml_path(house_xml.as_posix())
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    results_dict: dict[str, Any] = {
        "id": house_xml.stem,
        "bodies": {"n_total": 0, "moved": {}, "jitter": {}},
        "joints": {"n_total": 0, "n_fail": 0, "names": [], "percent": []},
    }

    all_bodies_ids = np.arange(model.nbody)
    root_bodies_ids = np.extract(model.body_rootid == all_bodies_ids, all_bodies_ids)
    free_bodies_ids = np.extract(model.body_dofnum[root_bodies_ids] == 6, root_bodies_ids)
    bodies_to_monitor_ids = free_bodies_ids.copy()  # TODO: don't include bodies within receptacles

    bodies = BodiesInfo(
        ids=bodies_to_monitor_ids,
        init_pos=data.xpos[bodies_to_monitor_ids].copy(),
        bef_pos=data.xpos[bodies_to_monitor_ids].copy(),
        aft_pos=data.xpos[bodies_to_monitor_ids].copy(),
        cum_dist=np.zeros(len(bodies_to_monitor_ids), dtype=np.float64),
    )
    results_dict["bodies"]["n_total"] = len(bodies_to_monitor_ids)
    has_bodies = results_dict["bodies"]["n_total"] > 0

    all_joints_ids = np.arange(model.njnt)
    joints_to_monitor_mask = np.isin(model.jnt_type, JOINTS_TO_CHECK)
    joints_to_monitor_ids = all_joints_ids[joints_to_monitor_mask]
    joints_to_monitor_qposadr = model.jnt_qposadr[joints_to_monitor_ids].astype(np.int64)
    joints_to_monitor_range_min = model.jnt_range[joints_to_monitor_ids, 0]
    joints_to_monitor_range_max = model.jnt_range[joints_to_monitor_ids, 1]
    joints_to_monitor_range_diff = np.abs(joints_to_monitor_range_max - joints_to_monitor_range_min)

    joints = JointsInfo(
        ids=joints_to_monitor_ids,
        qposadr=joints_to_monitor_qposadr,
        range_min=joints_to_monitor_range_min,
        range_max=joints_to_monitor_range_max,
        range_diff=joints_to_monitor_range_diff,
        init_qpos=data.qpos[joints_to_monitor_qposadr].copy(),
    )
    results_dict["joints"]["n_total"] = len(joints_to_monitor_ids)
    has_joints = results_dict["joints"]["n_total"] > 0

    n_settle_steps = int(settings.settle_time / settings.timestep)
    mj.mj_step(model, data, nstep=n_settle_steps)

    bodies.init_pos = data.xpos[bodies.ids].copy()
    bodies.bef_pos = data.xpos[bodies.ids].copy()
    bodies.aft_pos = data.xpos[bodies.ids].copy()

    n_monitor_steps = int(settings.monitor_time / settings.timestep)
    for _ in range(n_monitor_steps):
        mj.mj_step(model, data)
        # Monitor cummulative movement along each physics step
        if has_bodies:
            bodies.aft_pos = data.xpos[bodies.ids].copy()
            bodies_delta_dist = np.linalg.norm(bodies.aft_pos - bodies.bef_pos, axis=1)
            bodies.cum_dist += bodies_delta_dist
            bodies.bef_pos = bodies.aft_pos.copy()

    if has_bodies:
        bodies_dist = np.linalg.norm(data.xpos[bodies.ids] - bodies.init_pos, axis=1)

        # Look for the objects that moved a total distance (not cummulative)
        bodies_moved_mask = bodies_dist >= settings.body_dist_threshold
        bodies_moved_ids = np.extract(bodies_moved_mask, bodies.ids)
        bodies_moved_dist = np.extract(bodies_moved_mask, bodies_dist)
        bodies_moved_names = [model.body(bid).name for bid in bodies_moved_ids]

        # Look for the objects that jittered (cummulative distance)
        bodies_jitter_mask = bodies.cum_dist >= settings.body_jitter_threshold
        bodies_jitter_ids = np.extract(bodies_jitter_mask, bodies.ids)
        bodies_jitter_dist = np.extract(bodies_jitter_mask, bodies.cum_dist)
        bodies_jitter_names = [model.body(bid).name for bid in bodies_jitter_ids]

        results_dict["bodies"]["moved"]["n_fail"] = len(bodies_moved_ids)
        results_dict["bodies"]["moved"]["names"] = bodies_moved_names
        results_dict["bodies"]["moved"]["dist"] = bodies_moved_dist.tolist()

        results_dict["bodies"]["jitter"]["n_fail"] = len(bodies_jitter_ids)
        results_dict["bodies"]["jitter"]["names"] = bodies_jitter_names
        results_dict["bodies"]["jitter"]["dist"] = bodies_jitter_dist.tolist()

    if has_joints:
        joints_delta_qpos = np.abs(data.qpos[joints.qposadr] - joints.init_qpos)
        joints_delta_percent = joints_delta_qpos / joints.range_diff

        joints_detected_mask = joints_delta_percent >= settings.joint_percent_threshold
        joints_detected_ids = np.extract(joints_detected_mask, joints.ids)
        joints_detected_percent = np.extract(joints_detected_mask, joints_delta_percent)
        joints_detected_names = [model.joint(jid).name for jid in joints_detected_ids]

        results_dict["joints"]["n_fail"] = len(joints_detected_ids)
        results_dict["joints"]["names"] = joints_detected_names
        results_dict["joints"]["percent"] = joints_detected_percent.tolist()

    no_bodies_moved = results_dict["bodies"]["moved"].get("n_fail", 0) == 0
    no_bodies_jittered = results_dict["bodies"]["jitter"].get("n_fail", 0) == 0
    no_joints_drift = results_dict["joints"].get("n_fail", 0) == 0

    success = no_bodies_moved and no_bodies_jittered and no_joints_drift

    return success, results_dict


@pytest.mark.parametrize(
    ["dataset", "split"],
    [
        ("ithor", "train"),
        ("procthor-10k", "train"),
        ("procthor-10k", "val"),
        ("procthor-10k", "test"),
    ],
)
def test_house_stability(num_workers: int, dataset: str, split: str):
    dataset_id = f"{dataset}-{split}" if dataset != "ithor" else "ithor"
    houses_folder: Path = get_scenes_root() / dataset_id

    if dataset == "ithor":
        houses_xmls = [
            houses_folder / f"FloorPlan{idx}_physics.xml" for idx in TEST_HOUSES_IDS_ITHOR
        ]
    else:
        houses_xmls = [houses_folder / f"{split}_{idx}.xml" for idx in TEST_HOUSES_IDS]

    settings = Settings()
    worker_fn = partial(run_house_stability_check, settings=settings)

    test_results = {}
    n_success, n_total = 0, 0
    if num_workers > 1:
        results = p_uimap(worker_fn, houses_xmls, num_cpus=num_workers)
        for success, info in results:
            n_total += 1
            if success:
                n_success += 1
            else:
                test_results[info["id"]] = info
    else:
        for house_xml in tqdm(houses_xmls):
            success, info = run_house_stability_check(house_xml, settings)
            n_total += 1
            if success:
                n_success += 1
            else:
                test_results[info["id"]] = info

    results_folder = TEST_OUTPUT_DIR / dataset_id
    results_folder.mkdir(exist_ok=True, parents=True)

    with open(results_folder / "results.json", "w") as fhandle:
        json.dump(test_results, fhandle, indent=2)

    success_rate = n_success / n_total

    assert success_rate >= 0.9, "Must at least get 90% of houses stable"


@pytest.fixture(scope="module", autouse=True)
def setup_fn():
    if TEST_OUTPUT_DIR.is_dir():
        shutil.rmtree(TEST_OUTPUT_DIR, ignore_errors=True)

    yield

    print("TEST DONE")
