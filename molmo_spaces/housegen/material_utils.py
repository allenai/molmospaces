import numpy as np

# THOR's "no decal" materials (e.g. `Cup_Decals_Off_Mat`): Unity cutout materials with albedo
# alpha 0 under a cutoff of 1, so Unity never draws the overlay submesh that uses them.
DECALS_OFF_SUFFIX = "_Decals_Off_Mat"


def resolve_object_material_rgba(
    thor_name: str,
    thor_rgba: np.ndarray | None,
    object_rgba: np.ndarray,
    threshold_transparency: float,
) -> np.ndarray:
    """Return the rgba to give a THOR object's material in the house scene.

    A THOR material with an opaque-enough albedo wins. One with (near) zero alpha falls back to
    the object's own MJCF color, except for the "Decals Off" cutout slots: Unity never draws them,
    so they stay fully transparent instead of covering the object with a translucent white shell.
    """
    if thor_rgba is None:
        return object_rgba
    if thor_rgba[3] < threshold_transparency:
        if thor_name.endswith(DECALS_OFF_SUFFIX):
            rgba = np.array(object_rgba, dtype=float, copy=True)
            rgba[3] = 0.0
            return rgba
        return object_rgba
    return thor_rgba
