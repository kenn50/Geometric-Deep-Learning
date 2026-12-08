from pathlib import Path
from aitviewer.configuration import CONFIG as C
from aitviewer.viewer import Viewer
from aitviewer.renderables.smpl import SMPLSequence



def run():
    ROOT = Path(__file__).resolve().parent

    C.update_conf({
        "smplx_models": str(ROOT / "smplx_models")
    })

    path = ROOT / "amass/ACCAD/Male2MartialArtsPunches_c3d/E2 -  Jab right_poses.npz"

    motion = SMPLSequence.from_amass(
        str(path),
        fps_out=30
    )

    motion.mesh_seq.enabled = True
    motion.skeleton_seq.enabled = True

    viewer = Viewer()
    viewer.playback_fps = 30
    viewer.scene.add(motion)
    viewer.run()