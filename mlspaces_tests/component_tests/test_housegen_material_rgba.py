import numpy as np

from molmo_spaces.housegen.material_utils import resolve_object_material_rgba

THRESHOLD = 1e-7
OBJECT_RGBA = np.array([1.0, 1.0, 1.0, 0.5])


def test_decals_off_material_is_transparent() -> None:
    # THOR records the "no decal" cutout slot with alpha 0; it must not fall back to the
    # object's translucent white and cover the object (allenai/molmospaces#253).
    rgba = resolve_object_material_rgba(
        "Cup_Decals_Off_Mat", np.array([1.0, 1.0, 1.0, 0.0]), OBJECT_RGBA, THRESHOLD
    )
    assert rgba[3] == 0.0
    np.testing.assert_array_equal(rgba[:3], OBJECT_RGBA[:3])
    assert OBJECT_RGBA[3] == 0.5  # the object's material is not modified in place


def test_other_zero_alpha_material_keeps_object_color() -> None:
    rgba = resolve_object_material_rgba(
        "Glass_White_Mat", np.array([1.0, 1.0, 1.0, 0.0]), OBJECT_RGBA, THRESHOLD
    )
    np.testing.assert_array_equal(rgba, OBJECT_RGBA)


def test_opaque_thor_material_wins() -> None:
    thor = np.array([0.16, 0.16, 0.16, 1.0])
    rgba = resolve_object_material_rgba("Cup5_Mat", thor, OBJECT_RGBA, THRESHOLD)
    np.testing.assert_array_equal(rgba, thor)


def test_missing_thor_rgba_keeps_object_color() -> None:
    rgba = resolve_object_material_rgba("Custom_Mat", None, OBJECT_RGBA, THRESHOLD)
    np.testing.assert_array_equal(rgba, OBJECT_RGBA)
