from pathlib import Path
import tempfile
import unittest
import numpy as np
import mujoco
from hand.hand_model import load_hand, save_pose, write_mjcf

ROOT = Path(__file__).resolve().parents[1]


def _compile(hand, base):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "hand.xml"
        write_mjcf(hand, path, base)
        return mujoco.MjModel.from_xml_path(str(path))


class HandModelTests(unittest.TestCase):
    def test_left_hand_model_matches_measurements(self):
        hand = load_hand(ROOT / "hand" / "hand_left.toml")
        for base, extra_qpos in (("fixed", 0), ("free", 7), ("arm", 7)):
            m = _compile(hand, base)
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            self.assertEqual(m.nq, 20 + extra_qpos)
            pip, dip = (d.joint(f"index_{j}").qpos[0] for j in ("pip_flex", "dip_flex"))
            np.testing.assert_allclose(np.degrees(m.joint("index_pip_flex").range), [-24.4, 99.5], atol=1e-3)
            np.testing.assert_allclose(np.degrees(pip), 28.9, atol=1e-3)
            np.testing.assert_allclose(dip, hand["digits"]["index"]["dip_pip_ratio"] * pip, atol=1e-6)

    def test_left_thumb_is_on_minus_y(self):
        hand = load_hand(ROOT / "hand" / "hand_left.toml")
        m = _compile(hand, "fixed")
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.assertLess(d.site("thumb_pad").xpos[1], d.site("index_pad").xpos[1])


    def test_saved_pose_round_trips_through_toml(self):
        with tempfile.TemporaryDirectory() as tmp:
            toml_path = Path(tmp) / "hand_left.toml"
            original = (ROOT / "hand" / "hand_left.toml").read_text()
            toml_path.write_text(original)
            angles = {f"{n}_{j}": v for n, d in load_hand(toml_path)["digits"].items() for j, v in d["rest_deg"].items()}
            angles.update({f"arm_{j}": v for j, v in load_hand(toml_path)["arm"]["rest_deg"].items()})
            angles.update(index_pip_flex=40.0, thumb_cmc_abd=20.0, arm_elbow_flex=95.0)
            save_pose(toml_path, angles)
            self.assertEqual(load_hand(toml_path)["arm"]["rest_deg"]["elbow_flex"], 95.0)
            rest = load_hand(toml_path)["digits"]
            self.assertEqual(rest["index"]["rest_deg"]["pip_flex"], 40.0)
            self.assertEqual(rest["thumb"]["rest_deg"]["cmc_abd"], 20.0)
            self.assertEqual(rest["middle"]["rest_deg"]["pip_flex"], 28.9)
            range_section = original[original.index("[range_of_motion]"):original.index("[rest_pose]")]
            self.assertIn(range_section, toml_path.read_text())
            self.assertTrue(toml_path.with_name("hand_left_arm.xml").exists())

    def test_arm_hangs_straight_at_zero_and_mirrors_between_sides(self):
        wrists = {}
        for side in ("left", "right"):
            hand = load_hand(ROOT / "hand" / f"hand_{side}.toml")
            m = _compile(hand, "arm")
            d = mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m, d, 0)
            wrists[side] = d.body("wrist").xpos.copy()
            d.qpos[:7] = 0
            mujoco.mj_kinematics(m, d)
            arm = hand["arm"]
            hanging = np.array(arm["shoulder_mm"]) - [0, 0, arm["upper_arm_mm"] + arm["forearm_mm"]]
            np.testing.assert_allclose(d.body("wrist").xpos * 1000, hanging, atol=1e-6)
        np.testing.assert_allclose(wrists["left"], wrists["right"] * [1, -1, 1], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
