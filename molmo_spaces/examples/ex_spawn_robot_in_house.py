from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Literal

import mujoco as mj
import mujoco.viewer as mjviewer
import numpy as np
import tyro

from molmo_spaces.molmo_spaces_constants import get_scenes_root
from molmo_spaces.utils.lazy_loading_utils import install_objects_for_scene, install_scene_from_path
from molmo_spaces.utils.scene_maps import ProcTHORMap, iTHORMap


@dataclass
class ExampleArgs:
    @dataclass
    class HouseArgs:
        id: int = 31
        """Index of the house in the given dataset and split"""

        dataset: Literal[
            "ithor",
            "procthor-10k",
            "procthor-objaverse",
            "holodeck-objaverse",
        ] = "procthor-10k"
        """Identifier of the dataset for the house requested"""

        split: Literal["train", "val", "test"] = "train"
        """Identifier of the split variant for the house requested"""

    house: HouseArgs = field(default_factory=HouseArgs)
    """Arguments associated with a requested house"""

    agent_radius: float = 0.35
    """Safety radius used to represent the extents of the robot when sampling the position"""

    px_per_m: int = 200
    """Resolution of the grid (how many pixels in the occupancy map represent 1 meter)"""


@dataclass
class SimOptions:
    pause: bool = False
    new_object: bool = False
    object_name: str = ""
    all_objects_names: list[str] = field(default_factory=list)


def get_thormap(
    dataset: str,
    house_xml: Path,
    agent_radius: float,
    px_per_m: int,
) -> ProcTHORMap | iTHORMap:
    if dataset == "ithor":
        thormap = iTHORMap.from_mj_model_path(
            house_xml.as_posix(), agent_radius=agent_radius, px_per_m=px_per_m
        )
    else:
        thormap = ProcTHORMap.from_mj_model_path(
            house_xml.as_posix(), agent_radius=agent_radius, px_per_m=px_per_m
        )

    return thormap


def key_callback(keycode: int, sim_options: SimOptions) -> None:
    # print(f"{keycode=}")

    current_idx = sim_options.all_objects_names.index(sim_options.object_name)
    new_idx = current_idx
    match keycode:
        case 262:  # Right arrow
            new_idx = (current_idx + 1) % len(sim_options.all_objects_names)
        case 263:  # Left arrow
            new_idx = (current_idx - 1) % len(sim_options.all_objects_names)
            sim_options.object_name = sim_options.all_objects_names[new_idx]
        case 257:  # ENTER
            sim_options.new_object = True
        case 32:
            sim_options.pause = not sim_options.pause

    if new_idx != current_idx:
        sim_options.object_name = sim_options.all_objects_names[new_idx]
        print(f"object: {sim_options.object_name}")


def main() -> int:
    args = tyro.cli(ExampleArgs)

    scenes_root: Path = get_scenes_root()
    if args.house.dataset == "ithor":
        house_xml = scenes_root / "ithor" / f"FloorPlan{args.house.id}_physics.xml"
    else:
        house_xml = (
            scenes_root
            / f"{args.house.dataset}-{args.house.split}"
            / f"{args.house.split}_{args.house.id}.xml"
        )

    install_scene_from_path(house_xml)
    install_objects_for_scene(house_xml)

    _ = get_thormap(args.house.dataset, house_xml, args.agent_radius, args.px_per_m)

    spec = mj.MjSpec.from_file(house_xml.as_posix())

    model: mj.MjModel = spec.compile()
    data: mj.MjData = mj.MjData(model)

    mj.mj_forward(model, data)

    all_bodies_ids = np.arange(model.nbody)
    root_bodies_ids = np.extract(model.body_rootid == all_bodies_ids, all_bodies_ids)
    pick_bodies_ids = np.extract(model.body_dofnum[root_bodies_ids] == 6, root_bodies_ids)

    sim_options = SimOptions()
    sim_options.all_objects_names = [model.body(bid).name for bid in pick_bodies_ids]
    sim_options.object_name = sim_options.all_objects_names[0]

    fn_key_callback = partial(key_callback, sim_options=sim_options)

    with mjviewer.launch_passive(
        model,
        data,
        key_callback=fn_key_callback,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        assert isinstance(viewer, mjviewer.Handle), "Something went wrong, must have a valid Viewer"
        while viewer.is_running():
            if sim_options.new_object:
                sim_options.new_object = False

            if sim_options.pause:
                mj.mj_forward(model, data)
            else:
                t_start = data.time
                while data.time - t_start <= 1.0 / 60.0:
                    mj.mj_step(model, data)

            viewer.sync()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
