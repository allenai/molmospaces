import json
import os
import shutil
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import wandb
from PIL import Image
from tqdm import tqdm

from molmo_spaces.molmo_spaces_constants import get_scenes_root
from molmo_spaces.utils.lazy_loading_utils import install_objects_for_scene, install_scene_from_path
from molmo_spaces.utils.scene_maps import ProcTHORMap, iTHORMap

from .utils import WANDB_PROJECT_NAME

TEST_OUTPUT_DIR = Path(__file__).parent / "test_output" / "scenemap"
TEST_DATA_FOLDER = Path(__file__).parent / "data"
TEST_GENERATED_DATA_FRAMES = TEST_DATA_FOLDER / "scenemaps_frames.npz"
TEST_GENERATED_DATA_INFO = TEST_DATA_FOLDER / "scenemaps_info.json"
TEST_OCC_MAP_IOU_THRESHOLD = 0.98
TEST_ROOM_MAP_IDS_THRESHOLD = 0.98

SCENEMAP_FILENAME = "occupancy.png"
SCENEMAP_INFO_KEYS: tuple[str, ...] = (
    "world_to_map",
    "map_to_world",
    "px_per_m",
    "room_ids_to_name",
)


def generate_occupancy_map(
    dataset: str, house_xml: Path, house_name: str
) -> tuple[npt.NDArray[np.uint8], dict[str, Any]]:
    install_scene_from_path(house_xml)
    install_objects_for_scene(house_xml, exclude_thor=True)

    if dataset == "ithor":
        scenemap = iTHORMap.from_mj_model_path(house_xml.as_posix())
    else:
        scenemap = ProcTHORMap.from_mj_model_path(house_xml.as_posix())

    map_filepath = TEST_OUTPUT_DIR / house_name / SCENEMAP_FILENAME
    map_filepath.parent.mkdir(exist_ok=True, parents=True)
    scenemap.save(map_filepath.as_posix())

    with Image.open(map_filepath) as pil_img:
        img_occupancy_map = np.array(pil_img)

    info = dict(
        world_to_map=scenemap.world_to_map.tolist(),
        map_to_world=scenemap.map_to_world.tolist(),
        px_per_m=scenemap.px_per_m.item(),
        room_ids_to_name=scenemap.room_ids_to_name,
    )

    return img_occupancy_map, info


HOUSE_RENDER_TEST_CASES = [
    ("ithor", "", [1, 2, 3, 4, 5]),
    ("procthor-10k", "train", [1, 11, 21, 31, 41]),
    ("procthor-10k", "val", [1, 11, 21, 31, 41]),
    ("procthor-10k", "test", [1, 11, 21, 31, 41]),
]


@pytest.fixture
def saved_frames():
    if TEST_GENERATED_DATA_FRAMES.is_file():
        return np.load(TEST_GENERATED_DATA_FRAMES, allow_pickle=True)
    return None


@pytest.fixture
def saved_info():
    info = {}
    if TEST_GENERATED_DATA_INFO.is_file():
        with open(TEST_GENERATED_DATA_INFO) as fhandle:
            info = json.load(fhandle)

    return info


@pytest.mark.parametrize(
    ["dataset", "split", "house_indices"],
    HOUSE_RENDER_TEST_CASES,
)
def test_house_scenemap(
    saved_frames: Any,
    saved_info: Any,
    dry_run: bool,
    generate_test_data: bool,
    dataset: str,
    split: str,
    house_indices: list[int],
) -> None:
    if dry_run:
        return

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
            new_image, new_info = generate_occupancy_map(dataset, house_xml, house_name)
            if generate_test_data:
                continue

            exp_image = saved_frames[house_name]
            exp_info = saved_info[house_name]

            has_room_ids = new_info["room_ids_to_name"] and exp_info["room_ids_to_name"]

            if has_room_ids:
                new_occupancy = new_image[:, :, 0] > 0
                exp_occupancy = exp_image[:, :, 0] > 0

                new_roommap_ids = new_image[:, :, 2]
                exp_roommap_ids = exp_image[:, :, 2]
            else:
                new_occupancy = new_image > 0
                exp_occupancy = exp_image > 0

                new_roommap_ids = np.ones((42, 42), dtype=np.uint8)
                exp_roommap_ids = np.ones((42, 42), dtype=np.uint8)

            occupancy_iou = np.sum(new_occupancy & exp_occupancy) / np.sum(
                new_occupancy | exp_occupancy
            )

            matches = new_roommap_ids == exp_roommap_ids
            roommap_iou_ish = np.sum(matches).item() / np.prod(matches.shape).item()

            assert occupancy_iou >= TEST_OCC_MAP_IOU_THRESHOLD, (
                f"New occupancy map image doesn't match expected one for house '{house_name}'"
            )
            assert roommap_iou_ish >= TEST_ROOM_MAP_IDS_THRESHOLD, (
                f"New roommap ids layer doesn't match expected one for house '{house_name}'"
            )
            assert np.allclose(new_info["map_to_world"], exp_info["map_to_world"]), (
                f"Info entry 'map_to_world' doesn't match expected one for house '{house_name}'"
            )
            assert np.allclose(new_info["world_to_map"], exp_info["world_to_map"]), (
                f"Info entry 'world_to_map' doesn't match expected one for house '{house_name}'"
            )
            assert abs(new_info["px_per_m"] - exp_info["px_per_m"]) < 1e-3, (
                f"Info entry 'px_per_m' doesn't match expected one for house '{house_name}'"
            )
            if exp_info["room_ids_to_name"] is not None:
                exp_info["room_ids_to_name"] = {
                    int(key): val for key, val in exp_info["room_ids_to_name"].items()
                }
            assert new_info["room_ids_to_name"] == exp_info["room_ids_to_name"], (
                f"Info entry 'room_ids_to_name' doesn't match expected one for house '{house_name}'"
            )


@pytest.fixture(scope="module", autouse=True)
def setup_fn(pytestconfig):
    capture_manager = pytestconfig.pluginmanager.getplugin("capturemanager")
    push_wandb = pytestconfig.getoption("--push-wandb")
    generate_test_data = pytestconfig.getoption("--generate-test-data")
    dry_run = pytestconfig.getoption("--dry-run")

    if push_wandb and not os.environ.get("WANDB_API_KEY"):
        warnings.warn(
            "--push-wandb was given but WANDB_API_KEY is not set (e.g. PR from a fork); "
            "skipping the wandb push",
            stacklevel=1,
        )
        push_wandb = False

    if not dry_run and TEST_OUTPUT_DIR.is_dir():
        shutil.rmtree(TEST_OUTPUT_DIR, ignore_errors=True)

    yield

    if push_wandb and not generate_test_data:
        capture_manager.suspend_global_capture(in_=True)

        saved_frames = np.load(TEST_GENERATED_DATA_FRAMES, allow_pickle=True)
        saved_info = {}
        with open(TEST_GENERATED_DATA_INFO) as fhandle:
            saved_info = json.load(fhandle)

        DATETIME_NOW = datetime.now().strftime("%m%d%y-%H:%M:%S")
        run_name = f"datagen-ci-{DATETIME_NOW}-scenemaps"
        with wandb.init(project=WANDB_PROJECT_NAME, name=run_name) as run:
            for dataset, split, house_indices in HOUSE_RENDER_TEST_CASES:
                table = wandb.Table(
                    columns=["house-name", "new-view", "expected-view", "match-views", "match-info"]
                )
                for i in house_indices:
                    house_name = f"ithor-{i}" if dataset == "ithor" else f"{dataset}-{split}-{i}"
                    scenemap_filepath = TEST_OUTPUT_DIR / house_name / SCENEMAP_FILENAME
                    with Image.open(scenemap_filepath) as pil_img:
                        new_frame = np.array(pil_img)
                        new_info = {
                            "world_to_map": np.array(json.loads(pil_img.info["world_to_map"])),
                            "map_to_world": np.array(json.loads(pil_img.info["map_to_world"])),
                            "px_per_m": json.loads(pil_img.info["px_per_m"]),
                            "room_ids_to_name": json.loads(pil_img.info["room_ids_to_name"]),
                        }
                        if new_info["room_ids_to_name"] is not None:
                            new_info["room_ids_to_name"] = {
                                int(key): val for key, val in new_info["room_ids_to_name"].items()
                            }
                    exp_frame: np.ndarray = saved_frames[house_name]
                    exp_info = saved_info[house_name]
                    if exp_info["room_ids_to_name"] is not None:
                        exp_info["room_ids_to_name"] = {
                            int(key): val for key, val in exp_info["room_ids_to_name"].items()
                        }

                    has_room_ids = new_info["room_ids_to_name"] and exp_info["room_ids_to_name"]

                    if has_room_ids:
                        new_occupancy = new_frame[:, :, 0] > 0
                        exp_occupancy = exp_frame[:, :, 0] > 0

                        new_roommap_ids = new_frame[:, :, 2]
                        exp_roommap_ids = exp_frame[:, :, 2]
                    else:
                        new_occupancy = new_frame > 0
                        exp_occupancy = exp_frame > 0

                        new_roommap_ids = np.ones((42, 42), dtype=np.uint8)
                        exp_roommap_ids = np.ones((42, 42), dtype=np.uint8)

                    occupancy_iou = np.sum(new_occupancy & exp_occupancy) / np.sum(
                        new_occupancy | exp_occupancy
                    )

                    matches = new_roommap_ids == exp_roommap_ids
                    roommap_iou_ish = np.sum(matches).item() / np.prod(matches.shape).item()

                    frames_match = (
                        occupancy_iou >= TEST_OCC_MAP_IOU_THRESHOLD
                        and roommap_iou_ish >= TEST_ROOM_MAP_IDS_THRESHOLD
                    )
                    info_match = (
                        np.allclose(new_info["world_to_map"], exp_info["world_to_map"])
                        and np.allclose(new_info["map_to_world"], exp_info["map_to_world"])
                        and abs(new_info["px_per_m"] - exp_info["px_per_m"]) < 1e-3
                        and new_info["room_ids_to_name"] == exp_info["room_ids_to_name"]
                    )

                    table.add_data(
                        house_name,
                        wandb.Image(new_frame),
                        wandb.Image(exp_frame),
                        frames_match,
                        info_match,
                    )
                log_key = "ithor" if dataset == "ithor" else f"{dataset}-{split}"
                run.log({log_key: table})

        capture_manager.resume_global_capture()

    if generate_test_data:
        np_data: dict[str, Any] = {}
        json_data: defaultdict[str, dict] = defaultdict(dict)
        for dataset, split, house_indices in HOUSE_RENDER_TEST_CASES:
            house_type = "ithor" if dataset == "ithor" else f"{dataset}-{split}"

            for i in house_indices:
                house_name = f"{house_type}-{i}"
                house_rgb_path = TEST_OUTPUT_DIR / house_name / SCENEMAP_FILENAME
                with Image.open(house_rgb_path) as pil_img:
                    house_rgb = np.array(pil_img)
                    for key in SCENEMAP_INFO_KEYS:
                        json_data[house_name][key] = json.loads(pil_img.info[key])

                np_data[house_name] = house_rgb

        with open(TEST_GENERATED_DATA_INFO, "w") as fhandle:
            json.dump(json_data, fhandle, indent=4)

        np.savez_compressed(TEST_GENERATED_DATA_FRAMES, **np_data)

    print("TEST DONE")
