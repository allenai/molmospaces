import os
import shutil
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from molmo_spaces.configs.robot_configs import RobotConfigRegistry
