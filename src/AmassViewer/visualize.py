# Made by GPT 6.2 SOl

from pathlib import Path
from tempfile import TemporaryDirectory
from numpy.lib.npyio import NpzFile

import numpy as np

from aitviewer.configuration import CONFIG as C
from aitviewer.viewer import Viewer
from aitviewer.renderables.smpl import SMPLSequence


ROOT = Path(__file__).resolve().parent

C.update_conf({
    "smplx_models": str(ROOT / "smplx_models")
})


def run(
    amass_npz: str | NpzFile | None = None,
    mesh_enabled: bool = True,
    skeleton_enabled: bool = True,
    fps_out: int = 30
) -> None:

    if amass_npz is None:
        amass_npz = str(
            ROOT / "amass/ACCAD/Male2MartialArtsPunches_c3d/"
            "E2 -  Jab right_poses.npz"
        )

    if isinstance(amass_npz, str):
        motion = SMPLSequence.from_amass(
            amass_npz,
            fps_out=fps_out
        )

    elif isinstance(amass_npz, NpzFile):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "motion.npz"

            np.savez(path, **dict(amass_npz))

            motion = SMPLSequence.from_amass(
                str(path),
                fps_out=fps_out
            )

    else:
        raise TypeError("Expected str, NpzFile or None")

    motion.mesh_seq.enabled = mesh_enabled
    motion.skeleton_seq.enabled = skeleton_enabled

    viewer = Viewer()
    viewer.playback_fps = fps_out
    viewer.scene.add(motion)
    viewer.run()