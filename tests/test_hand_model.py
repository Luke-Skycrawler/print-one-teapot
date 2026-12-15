from pathlib import Path
import tempfile
import unittest
import numpy as np
import mujoco
from hand.hand_model import load_hand, write_mjcf

ROOT = Path(__file__).resolve().parents[1]


def _compile(hand, free_base):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "hand.xml"
        write_mjcf(hand, path, free_base)
        return mujoco.MjModel.from_xml_path(str(path))


class HandModelTests(unittest.TestCase):
    def test_left_hand_model_matches_measurements(self):
        hand = load_hand(ROOT / "hand" / "hand_left.toml")
        for free_base, extra_qpos in ((False, 0), (True, 7)):
            m = _compile(hand, free_base)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            self.assertEqual(m.nq, 20 + extra_qpos)
            pip, dip = (d.joint(f"index_{j}").qpos[0] for j in ("pip_flex", "dip_flex"))
            np.testing.assert_allclose(np.degrees(m.joint("index_pip_flex").range), [-24.4, 99.5], atol=1e-3)
            np.testing.assert_allclose(np.degrees(pip), 28.9, atol=1e-3)
            np.testing.assert_allclose(dip, hand["digits"]["index"]["dip_pip_ratio"] * pip, atol=1e-6)

    def test_left_thumb_is_on_minus_y(self):
        hand = load_hand(ROOT / "hand" / "hand_left.toml")
        m = _compile(hand, False)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.assertLess(d.site("thumb_pad").xpos[1], d.site("index_pad").xpos[1])


if __name__ == "__main__":
    unittest.main()
