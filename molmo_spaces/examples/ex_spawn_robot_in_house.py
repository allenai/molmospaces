from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco as mj
import mujoco.viewer as mjviewer
import tyro

from molmo_spaces.molmo_spaces_constants import get_scenes_root
from molmo_spaces.utils.lazy_loading_utils import install_objects_for_scene, install_scene_from_path


@dataclass
class ExampleArgs:
    @dataclass
    class HouseArgs:
        id: int
        dataset: Literal["ithor", "procthor-10k", "procthor-objaverse", "holodeck-objaverse"]
        split: Literal["train", "val", "test"] = "train"

    house: HouseArgs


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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
