"""Hand measurement TOML -> averaged hand data -> MuJoCo MJCF model.

Run `python hand/hand_model.py` to regenerate hand/hand_<side>.xml (wrist fixed), hand/hand_<side>_free.xml
(wrist free) and hand/hand_<side>_arm.xml (shoulder fixed, arm and hand) from every hand/hand_<side>.toml, then
inspect with `python -m mujoco.viewer --mjcf hand/hand_left.xml`.
"""
from pathlib import Path
import re
import tempfile
import tomllib
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

FINGERS = ["index", "middle", "ring", "little"]
SIDES = ("right", "left")
ARM_JOINTS = ["shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev"]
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
        "arm" holds "shoulder_mm" (body frame), "upper_arm_mm", "forearm_mm", "upper_arm_radius_mm",
        "forearm_radius_mm", "range_deg" and "rest_deg"; a missing arm rest angle becomes 0 (arm hanging),
        clipped to its range.
    """
    t = tomllib.loads(Path(path).read_text())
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
    arm, side = t["arm"], t["subject"]["side"]
    s = 1 if side == "right" else -1
    arm_rest = {j: _mean(rest["arm"].get(j, [])) if rest["arm"].get(j) else float(np.clip(0, *rom["arm"][j])) for j in ARM_JOINTS}
    return {"side": side, "digits": digits, "arm": {
        "shoulder_mm": [-_mean(arm["shoulder_behind_lips_mm"]), -s * _mean(arm["shoulder_from_neck_mm"]), -_mean(arm["shoulder_below_lips_mm"])],
        **{k: _mean(arm[k]) for k in ("upper_arm_mm", "forearm_mm", "upper_arm_radius_mm", "forearm_radius_mm")},
        "range_deg": rom["arm"], "rest_deg": arm_rest}}


def _quat(axis, deg):
    half = np.radians(deg) / 2
    return np.r_[np.cos(half), np.sin(half) * np.asarray(axis, float)]


def _qmul(a, b):
    w1, v1, w2, v2 = a[0], a[1:], b[0], b[1:]
    return np.r_[w1 * w2 - v1 @ v2, w1 * v2 + w2 * v1 + np.cross(v1, v2)]


def _fmt(v):
    return " ".join(f"{x:.6g}" for x in np.atleast_1d(v))


def _contact_site(parent, name, pos, normal, size):
    ET.SubElement(parent, "site", name=name, pos=_fmt(pos), zaxis=_fmt(normal), size=_fmt(size))


def write_mjcf(hand, path, base):
    """Write the hand as an MJCF model (metres, degrees) with a "rest" keyframe and palm-side contact sites.

    Every site is a point on the palm-side skin whose z axis points out of the skin: "<digit>_pad" (fingertip
    pad), "<finger>_proximal_pad" and "<finger>_middle_pad" (between the knuckles), "thumb_middle_pad",
    "<digit>_knuckle" (palm side of the MCP joint), "thenar" (the pad below the thumb) and "palm".

    Hand frame = palm frame mirrored for the left hand, so it stays right-handed: x toward the middle
    MCP, z out of the back of the hand, thumb on +y (right hand) or -y (left hand). Flexion turns toward
    the palm, abduction toward the thumb, matching the TOML sign conventions. Joints sit at the knuckle
    points of the palm frame and segment lengths are knuckle-to-knuckle, so joint centres are approximate.

    With base "arm" the world is the body frame (origin at the lips, x forward, y to the player's left, z up):
    the shoulder is fixed there and the upper arm, forearm and wrist joints carry the hand. Their axes mirror
    between sides, so the same angles give mirrored poses.

    Args:
        hand (dict): output of load_hand.
        path (str | Path): MJCF file to write.
        base (str): "fixed" welds the wrist to the world, "free" gives it a free joint, "arm" hangs it on the arm.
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
    rest_qpos = [0, 0, 0, 1, 0, 0, 0] if base == "free" else []
    parent = world
    if base == "arm":
        arm = hand["arm"]
        shoulder = ET.SubElement(world, "body", name="upper_arm", pos=_fmt(np.array(arm["shoulder_mm"]) / 1000))
        forearm = ET.SubElement(shoulder, "body", name="forearm", pos=_fmt([0, 0, -arm["upper_arm_mm"] / 1000]))
        parent = ET.SubElement(forearm, "body", name="wrist", pos=_fmt([0, 0, -arm["forearm_mm"] / 1000]),
                               quat=_fmt(Rotation.from_matrix([[0, s, 0], [0, 0, -s], [-1, 0, 0]]).as_quat(scalar_first=True)))
        axes = {"shoulder_flex": (shoulder, [0, -1, 0]), "shoulder_abd": (shoulder, [-s, 0, 0]), "shoulder_rot": (shoulder, [0, 0, s]),
                "elbow_flex": (forearm, [0, -1, 0]), "forearm_pron": (forearm, [0, 0, s]),
                "wrist_flex": (parent, [0, 1, 0]), "wrist_dev": (parent, [0, 0, s])}
        for j in ARM_JOINTS:
            body, axis = axes[j]
            ET.SubElement(body, "joint", name=f"arm_{j}", axis=_fmt(axis), range=_fmt(arm["range_deg"][j]))
            rest_qpos.append(np.radians(arm["rest_deg"][j]))
        ET.SubElement(shoulder, "geom", fromto=_fmt([0, 0, 0, 0, 0, -arm["upper_arm_mm"] / 1000]), size=_fmt(arm["upper_arm_radius_mm"] / 1000))
        ET.SubElement(forearm, "geom", fromto=_fmt([0, 0, 0, 0, 0, -(arm["forearm_mm"] - arm["forearm_radius_mm"]) / 1000]),
                      size=_fmt(arm["forearm_radius_mm"] / 1000))
    wrist = parent if base == "arm" else ET.SubElement(world, "body", name="wrist")
    if base == "free":
        ET.SubElement(wrist, "freejoint", name="wrist_free")
    middle = hand["digits"]["middle"]
    _contact_site(wrist, "palm", [0.55 * middle["base_mm"][0] / 1000, 0, -(middle["thickness_mm"][0] + middle["width_mm"][0]) / 4000], [0, 0, -1], 0.01)
    equality = ET.SubElement(root, "equality")

    for name, d in hand["digits"].items():
        is_thumb = name == "thumb"
        base = np.array(d["base_mm"], float) / 1000 * [1, s, 1]
        radius = [(t + w) / 4000 for t, w in zip(d["thickness_mm"], d["width_mm"])]
        length = [v / 1000 for v in d["length_mm"]]
        palm_side = np.array([0, -s, 0] if is_thumb else [0, 0, -1])
        half_thickness = [v / 2000 for v in d["thickness_mm"]]
        if not is_thumb:
            _contact_site(wrist, f"{name}_knuckle", base + [0, 0, -radius[0]], [0, 0, -1], 0.005)
        ET.SubElement(wrist, "geom", name=f"{name}_metacarpal" if not is_thumb else "thumb_base", fromto=_fmt(np.r_[0, 0, 0, base]), size=_fmt(radius[0]))
        quat = _qmul(_quat([0, 0, 1], s * d["axis_deg"]), _quat([0, 1, 0], d["elevation_deg"]))
        body = ET.SubElement(wrist, "body", name=f"{name}_proximal", pos=_fmt(base), quat=_fmt(quat))
        flex_axis = [0, 0, -s] if is_thumb else [0, 1, 0]
        if is_thumb:
            # flex, abd, then rot: the metacarpal direction is azimuth -cmc_flex, elevation cmc_abd, and rot spins it
            # about its own length (pronation turns the pad toward the palm), completing the saddle joint
            joints = [("cmc_flex", [0, 0, -s]), ("cmc_abd", [0, 1, 0]), ("cmc_rot", [s, 0, 0])], [("mcp_flex", flex_axis)], [("ip_flex", flex_axis)]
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
            if is_thumb and k == 0:
                _contact_site(body, "thenar", [0.4 * length[0], 0, -radius[0]], [0, 0, -1], 0.01)
            elif k < 2:
                _contact_site(body, f"{name}_{['proximal', 'middle'][k]}_pad", np.r_[length[k] / 2, 0, 0] + palm_side * half_thickness[k], palm_side, 0.005)
            if is_thumb and k == 1:
                _contact_site(body, "thumb_knuckle", palm_side * half_thickness[1], palm_side, 0.005)
        _contact_site(body, f"{name}_pad", np.r_[length[2] - d["pad_from_tip_mm"] / 1000, 0, 0] + palm_side * half_thickness[2],
                      palm_side, d["pad_diameter_mm"] / 2000)
        if not is_thumb:
            ET.SubElement(equality, "joint", joint1=f"{name}_dip_flex", joint2=f"{name}_pip_flex", polycoef=_fmt([0, d["dip_pip_ratio"], 0, 0, 0]))

    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframe, "key", name="rest", qpos=_fmt(rest_qpos))
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="unicode")


def arms_xml(hands):
    """Arms hanging from their fixed shoulders (side -> load_hand output) as one MJCF string. Every name but the
    "rest" keyframe's is prefixed "<side>_"; the rest keyframe lists the sides in the given order."""
    root = None
    with tempfile.TemporaryDirectory() as tmp:
        for side, hand in hands.items():
            write_mjcf(hand, Path(tmp) / f"{side}.xml", "arm")
            arm = ET.parse(Path(tmp) / f"{side}.xml").getroot()
            for element in arm.iter():
                for attr in ("name", "joint1", "joint2"):
                    if attr in element.attrib and element.tag != "key":
                        element.set(attr, f"{side}_{element.get(attr)}")
            if root is None:
                root, rest = arm, arm.find("keyframe/key")
            else:
                root.find("worldbody").extend(arm.find("worldbody").findall("body"))
                root.find("equality").extend(arm.find("equality"))
                rest.set("qpos", f"{rest.get('qpos')} {arm.find('keyframe/key').get('qpos')}")
    return ET.tostring(root, encoding="unicode")


def write_models(toml_path):
    """Regenerate <stem>.xml (wrist fixed), <stem>_free.xml (wrist free) and <stem>_arm.xml next to a hand TOML."""
    hand = load_hand(toml_path)
    write_mjcf(hand, toml_path.with_suffix(".xml"), "fixed")
    for base in ("free", "arm"):
        write_mjcf(hand, toml_path.with_name(f"{toml_path.stem}_{base}.xml"), base)


def save_pose(toml_path, angles_deg):
    """Write posed joint angles into a hand TOML's [rest_pose], then regenerate the XMLs.

    Args:
        toml_path (str | Path): hand measurement TOML.
        angles_deg (dict): "<digit or arm>_<joint>" -> degrees, for every joint listed in [rest_pose]. DIP angles
            are not saved: load_hand derives them from PIP through the coupling ratio.
    """
    toml_path = Path(toml_path)
    text = toml_path.read_text()
    start = text.index("[rest_pose]")
    end = text.find("\n[", start)
    end = len(text) if end < 0 else end
    section = text[start:end]
    hand = load_hand(toml_path)
    for name, part in [*hand["digits"].items(), ("arm", hand["arm"])]:
        angles = ", ".join(f"{j} = [{angles_deg[f'{name}_{j}']:.1f}]" for j in part["rest_deg"])
        section = re.sub(rf"(?m)^{name} = \{{.*\}}.*$", f"{name} = {{ {angles} }}", section)
    toml_path.write_text(text[:start] + section + text[end:])
    write_models(toml_path)


if __name__ == "__main__":
    for toml_path in sorted(Path(__file__).parent.glob("hand_*.toml")):
        if "template" not in toml_path.stem:
            write_models(toml_path)
            print("wrote", toml_path.stem + ".xml", toml_path.stem + "_free.xml", toml_path.stem + "_arm.xml")
