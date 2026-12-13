import os
import shutil
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import msgspec
import mujoco as mj
import numpy as np
import pytest
import wandb
from PIL import Image
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from molmo_spaces.molmo_spaces_constants import get_scenes_root
from molmo_spaces.renderer.opengl_rendering import MjOpenGLRenderer
from molmo_spaces.utils.lazy_loading_utils import install_objects_for_scene, install_scene_from_path

from .utils import WANDB_PROJECT_NAME

TEST_OUTPUT_DIR = Path(__file__).parent / "test_output" / "renderer"
TEST_DATA_FOLDER = Path(__file__).parent / "data"
TEST_HOUSES_RENDER_DATA = TEST_DATA_FOLDER / "render_house.yaml"

VIEWPORT: tuple[int, int] = (800, 600)


@dataclass
class CameraPose:
    pos: list[float]
    xyaxes: list[float]


DEFAULT_CAMERA_POSE = CameraPose(
    pos=[0.619, 0.834, 1.993], xyaxes=[-0.715, 0.699, 0.000, -0.283, -0.289, 0.915]
)

with open(TEST_HOUSES_RENDER_DATA) as fhandle:
    CAMERA_POSES = msgspec.yaml.decode(fhandle.read(), type=dict[str, CameraPose])


def xyaxes_to_quat(x_axis: np.ndarray, y_axis: np.ndarray) -> np.ndarray:
    x_axis_n = x_axis / np.linalg.norm(x_axis)
    y_axis_n = y_axis / np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis_n, y_axis_n)
    z_axis_n = z_axis / np.linalg.norm(z_axis)

    rotmat = np.column_stack((x_axis_n, y_axis_n, z_axis_n))
    return R.from_matrix(rotmat).as_quat(scalar_first=True)


def take_render_for_house(house_xml: Path, house_name: str) -> np.ndarray:
    install_scene_from_path(house_xml)
    install_objects_for_scene(house_xml, exclude_thor=True)

    cam_pose = CAMERA_POSES.get(house_name, DEFAULT_CAMERA_POSE)

    cam_pos = np.array(cam_pose.pos)
    cam_axis_x = np.array(cam_pose.xyaxes[:3])
    cam_axis_y = np.array(cam_pose.xyaxes[3:])
    cam_quat = xyaxes_to_quat(cam_axis_x, cam_axis_y)

    spec = mj.MjSpec.from_file(house_xml.as_posix())
    spec.worldbody.add_camera(
        name="main",
        pos=cam_pos.tolist(),
        quat=cam_quat.tolist(),
        resolution=VIEWPORT,
        proj=mj.mjtProjection.mjPROJ_PERSPECTIVE,
    )

    model: mj.MjModel = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    renderer = MjOpenGLRenderer(model, width=VIEWPORT[0], height=VIEWPORT[1])

    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "main")

    renderer.update(data, camera=cam)
    pixels = renderer.render()

    img_path = TEST_OUTPUT_DIR / house_name / "render_rgb.png"
    img_path.parent.mkdir(exist_ok=True, parents=True)

    pil_image = Image.fromarray(pixels)
    pil_image.save(img_path)

    return pixels


HOUSE_RENDER_TEST_CASES = [
    ("ithor", "", [1, 2, 3, 4, 5]),
    ("procthor-10k", "train", [1, 11, 21, 31, 41]),
    ("procthor-10k", "val", [1, 11, 21, 31, 41]),
    ("procthor-10k", "test", [1, 11, 21, 31, 41]),
]


@pytest.mark.parametrize(
    ["dataset", "split", "house_indices"],
    HOUSE_RENDER_TEST_CASES,
)
def test_house_render(dataset: str, split: str, house_indices: list[int]) -> None:
    scenes_root: Path = get_scenes_root()
    if dataset == "ithor":
        house_xmls = [
            scenes_root / "ithor" / f"FloorPlan{idx}_physics.xml" for idx in house_indices
        ]
        house_names = [f"ithor-{idx}" for idx in house_indices]
    else:
        house_xmls = [
            scenes_root / f"{dataset}-{split}" / f"{split}_{idx}.xml" for idx in house_indices
        ]
        house_names = [f"{dataset}-{split}-{idx}" for idx in house_indices]

    with tqdm(zip(house_xmls, house_names), total=len(house_xmls)) as pbar:
        for house_xml, house_name in pbar:
            pbar.set_description(house_name)
            take_render_for_house(house_xml, house_name)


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

        DATETIME_NOW = datetime.now().strftime("%m%d%y-%H:%M:%S")
        run_name = f"datagen-ci-{DATETIME_NOW}-renderer"
        with wandb.init(project=WANDB_PROJECT_NAME, name=run_name) as run:
            for dataset, split, house_indices in HOUSE_RENDER_TEST_CASES:
                table = wandb.Table(columns=["house-name", "new-view", "expected-view", "match"])
                for i in house_indices:
                    house_name = f"ithor-{i}" if dataset == "ithor" else f"{dataset}-{split}-{i}"
                    house_rgb_path = TEST_OUTPUT_DIR / house_name / "render_rgb.png"
                    with Image.open(house_rgb_path) as pil_img:
                        house_rgb = np.array(pil_img)
                    # TODO(wilbert): read from the expected image data
                    house_rgb_expected = house_rgb.copy()
                    # TODO(wilbert): compute MSE difference to check if results are close
                    images_match = True

                    table.add_data(
                        house_name,
                        wandb.Image(house_rgb),
                        wandb.Image(house_rgb_expected),
                        images_match,
                    )
                log_key = "ithor" if dataset == "ithor" else f"{dataset}-{split}"
                run.log({log_key: table})

        capture_manager.resume_global_capture()

    print("TEST DONE")
