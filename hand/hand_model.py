"""Hand measurement TOML -> averaged hand data -> MuJoCo MJCF model.

Run `python hand/hand_model.py` to regenerate hand/hand_<side>.xml (wrist fixed) and
hand/hand_<side>_free.xml (wrist free) from every hand/hand_<side>.toml, then inspect with
`python -m mujoco.viewer --mjcf hand/hand_left.xml`.
"""
from pathlib import Path
import tomllib
import xml.etree.ElementTree as ET
import numpy as np

FINGERS = ["index", "middle", "ring", "little"]
LITERATURE_DIP_PIP_RATIO = 2 / 3  # Rijpkema & Girard 1991, "Computer animation of knowledge-based human grasping"


def _mean(values):
    return float(np.mean(values)) if values else None


def _fit_ratio(samples):
    pip, dip = np.array(samples, float).T
    return float(pip @ dip / (pip @ pip))


def load_hand(path):
    """Read a hand measurement TOML and reduce it to one value per quantity.

    Args:
        path (str | Path): hand measurement file filled from hand_measurements_template.toml.

    Returns:
        dict: {"side": "left" | "right", "digits": {name: digit}} for index, middle, ring, little and thumb.
        Each digit holds "base_mm" (MCP or thumb CMC, palm frame), "axis_deg", "elevation_deg",
        "length_mm", "thickness_mm", "width_mm" (proximal, middle, distal), "pad_diameter_mm",
        "pad_from_tip_mm", "range_deg" and "rest_deg" (joint name -> [min, max] / angle) and
        "dip_pip_ratio" (None for the thumb). A missing rest angle becomes the middle of its range;
        missing coupling samples fall back to the index fit, then to the literature ratio.
    """
    t = tomllib.load(open(path, "rb"))
    palm, seg, thick, pad, rom, rest, coupling = (t[k] for k in ("palm", "segments", "thickness", "pad", "range_of_motion", "rest_pose", "coupling"))
    index_samples = coupling.get("index_samples")
    digits = {}
    for name in FINGERS + ["thumb"]:
        is_thumb = name == "thumb"
        parts = ["proximal", "middle", "distal"]
        ranges = rom[name]
        digits[name] = {
            "base_mm": palm["thumb_cmc_xyz_mm" if is_thumb else f"{name}_mcp_xyz_mm"],
            "axis_deg": _mean(palm["thumb_metacarpal_axis_deg" if is_thumb else f"{name}_axis_deg"]),
            "elevation_deg": (_mean(palm["thumb_metacarpal_elevation_deg"]) or 0.0) if is_thumb else 0.0,
            "length_mm": [_mean(seg[name][f"{p}_mm"]) for p in parts],
            "thickness_mm": [_mean(thick[name][f"{p}_thickness_mm"]) for p in parts],
            "width_mm": [_mean(thick[name][f"{p}_width_mm"]) for p in parts],
            "pad_diameter_mm": _mean(pad[name]["contact_diameter_mm"]),
            "pad_from_tip_mm": _mean(pad[name]["center_from_tip_mm"]),
            "range_deg": ranges,
            "rest_deg": {j: _mean(rest[name].get(j, [])) if rest[name].get(j) else float(np.mean(ranges[j])) for j in ranges if j != "dip_flex"},
            "dip_pip_ratio": None if is_thumb else _fit_ratio(coupling.get(f"{name}_samples") or index_samples)
            if (coupling.get(f"{name}_samples") or index_samples) else LITERATURE_DIP_PIP_RATIO,
        }
    return {"side": t["subject"]["side"], "digits": digits}


def _quat(axis, deg):
    half = np.radians(deg) / 2
    return np.r_[np.cos(half), np.sin(half) * np.asarray(axis, float)]


def _qmul(a, b):
    w1, v1, w2, v2 = a[0], a[1:], b[0], b[1:]
    return np.r_[w1 * w2 - v1 @ v2, w1 * v2 + w2 * v1 + np.cross(v1, v2)]


def _fmt(v):
    return " ".join(f"{x:.6g}" for x in np.atleast_1d(v))


def write_mjcf(hand, path, free_base):
    """Write the hand as an MJCF model (metres, degrees) with a "rest" keyframe and one pad site per digit.

    World frame = palm frame mirrored for the left hand, so it stays right-handed: x toward the middle
    MCP, z out of the back of the hand, thumb on +y (right hand) or -y (left hand). Flexion turns toward
    the palm, abduction toward the thumb, matching the TOML sign conventions. Joints sit at the knuckle
    points of the palm frame and segment lengths are knuckle-to-knuckle, so joint centres are approximate.

    Args:
        hand (dict): output of load_hand.
        path (str | Path): MJCF file to write.
        free_base (bool): True gives the wrist a free joint (moving base), False welds it to the world.
    """
    s = 1 if hand["side"] == "right" else -1
    root = ET.Element("mujoco", model=f"hand_{hand['side']}")
    ET.SubElement(root, "compiler", angle="degree")
    ET.SubElement(root, "option", gravity="0 0 0")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "joint", type="hinge", limited="true", damping="0.002", armature="1e-5")
    ET.SubElement(default, "geom", type="capsule", contype="0", conaffinity="0", rgba="0.92 0.76 0.65 1")
    ET.SubElement(default, "site", type="sphere", rgba="0.85 0.1 0.1 0.8")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 0.5", dir="0 0 -1")
    wrist = ET.SubElement(world, "body", name="wrist")
    if free_base:
        ET.SubElement(wrist, "freejoint", name="wrist_free")
    equality = ET.SubElement(root, "equality")
    rest_qpos = [0, 0, 0, 1, 0, 0, 0] if free_base else []

    for name, d in hand["digits"].items():
        is_thumb = name == "thumb"
        base = np.array(d["base_mm"], float) / 1000 * [1, s, 1]
        radius = [(t + w) / 4000 for t, w in zip(d["thickness_mm"], d["width_mm"])]
        length = [v / 1000 for v in d["length_mm"]]
        ET.SubElement(wrist, "geom", name=f"{name}_metacarpal" if not is_thumb else "thumb_base", fromto=_fmt(np.r_[0, 0, 0, base]), size=_fmt(radius[0]))
        quat = _qmul(_quat([0, 0, 1], s * d["axis_deg"]), _quat([0, 1, 0], d["elevation_deg"]))
        body = ET.SubElement(wrist, "body", name=f"{name}_proximal", pos=_fmt(base), quat=_fmt(quat))
        flex_axis = [0, 0, -s] if is_thumb else [0, 1, 0]
        if is_thumb:
            # flex before abd: the metacarpal direction is then azimuth -cmc_flex, elevation cmc_abd
            joints = [("cmc_flex", [0, 0, -s]), ("cmc_abd", [0, 1, 0])], [("mcp_flex", flex_axis)], [("ip_flex", flex_axis)]
        else:
            joints = [("mcp_abd", [0, 0, s]), ("mcp_flex", flex_axis)], [("pip_flex", flex_axis)], [("dip_flex", flex_axis)]
        for k, segment_joints in enumerate(joints):
            if k:
                body = ET.SubElement(body, "body", name=f"{name}_{['proximal', 'middle', 'distal'][k]}", pos=_fmt([length[k - 1], 0, 0]))
            for j, axis in segment_joints:
                ET.SubElement(body, "joint", name=f"{name}_{j}", axis=_fmt(axis), range=_fmt(d["range_deg"][j]))
                rest = d["rest_deg"][j] if j != "dip_flex" else d["dip_pip_ratio"] * d["rest_deg"]["pip_flex"]
                rest_qpos.append(np.radians(rest))
            ET.SubElement(body, "geom", fromto=_fmt([0, 0, 0, length[k], 0, 0]), size=_fmt(radius[k]))
        pad_offset = [0, -s * d["thickness_mm"][2] / 2000, 0] if is_thumb else [0, 0, -d["thickness_mm"][2] / 2000]
        ET.SubElement(body, "site", name=f"{name}_pad", pos=_fmt(np.r_[length[2] - d["pad_from_tip_mm"] / 1000, 0, 0] + pad_offset),
                      size=_fmt(d["pad_diameter_mm"] / 2000))
        if not is_thumb:
            ET.SubElement(equality, "joint", joint1=f"{name}_dip_flex", joint2=f"{name}_pip_flex", polycoef=_fmt([0, d["dip_pip_ratio"], 0, 0, 0]))

    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframe, "key", name="rest", qpos=_fmt(rest_qpos))
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="unicode")


if __name__ == "__main__":
    here = Path(__file__).parent
    for toml_path in sorted(here.glob("hand_*.toml")):
        if "template" in toml_path.stem:
            continue
        hand = load_hand(toml_path)
        write_mjcf(hand, here / f"{toml_path.stem}.xml", free_base=False)
        write_mjcf(hand, here / f"{toml_path.stem}_free.xml", free_base=True)
        print("wrote", toml_path.stem + ".xml", toml_path.stem + "_free.xml")
