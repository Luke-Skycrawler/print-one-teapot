include <chamber_octagon.scad>

// Parametric AIR volume, in the coordinates of assets/m1911.stl, in mm.
// The magazine profile/frame are fitted to m1911_interior_grip.stl. The barrel
// follows the original axis and uses the exact octagon shared with the
// mouthpiece outlet. This is an air volume, not a printable outer shell.

magazine_inset = 2.5;  // inward normal offset of each profile side and end
magazine_original_depth = 12.8700453946;
barrel_length = 171.750118904;
barrel_down_offset = 1.0; // mm toward the grip, maintains a usable junction
component = "combined"; // [combined,magazine,barrel]

assert(magazine_inset >= 0 && 2*magazine_inset < magazine_original_depth);
assert(barrel_length > 0 && chamber_bore_scale > 0);

// Four-sided profile in the fitted magazine plane, before the inset.
magazine_profile = [
    [17.4242584191,-61.6863009462], [17.4242584191,56.6025577841],
    [-17.4242584191,61.6863009462], [-16.7583576911,-52.5722284991]
];
magazine_center = [160.0612471365,89.0651025634,55.5935678482];
mag_axis_depth = [-0.7830752779,-0.6219269323,0];
mag_axis_width = [-0.4227999597,0.5323522406,-0.7333766331];
mag_axis_length = [0.4561066797,-0.5742891108,-0.6798225606];

barrel_tip = [52.2207505701,224.8567045093,19.5656668167];
barrel_axis = [0.5332004644,-0.6713604058,0.5147547670];
barrel_up = [-0.3201398532,0.4030917322,0.8573374655];
// Reflection in X leaves the symmetric octagon unchanged and provides a
// right-handed extrusion frame.
barrel_right = [0.7830758195,0.6219262503,0.0000005229];

module magazine_air() {
    start = magazine_center-mag_axis_depth*(magazine_original_depth/2-magazine_inset);
    multmatrix([
        [mag_axis_width[0],mag_axis_length[0],mag_axis_depth[0],start[0]],
        [mag_axis_width[1],mag_axis_length[1],mag_axis_depth[1],start[1]],
        [mag_axis_width[2],mag_axis_length[2],mag_axis_depth[2],start[2]],
        [0,0,0,1]
    ]) linear_extrude(height=magazine_original_depth-2*magazine_inset,convexity=10)
        offset(delta=-magazine_inset) polygon(magazine_profile);
}

module barrel_air() {
    start = barrel_tip-barrel_down_offset*barrel_up;
    multmatrix([
        [barrel_right[0],barrel_up[0],barrel_axis[0],start[0]],
        [barrel_right[1],barrel_up[1],barrel_axis[1],start[1]],
        [barrel_right[2],barrel_up[2],barrel_axis[2],start[2]],
        [0,0,0,1]
    ]) linear_extrude(height=barrel_length,convexity=10)
        translate([0,-chamber_height/2])
            polygon(chamber_air_octagon(outer_half_width,chamber_height,chamber_wall,
                                        inner_corner_cut,inner_bottom_left_cut,
                                        chamber_bore_scale));
}

if (component == "combined") union() { magazine_air(); barrel_air(); }
else if (component == "magazine") magazine_air();
else if (component == "barrel") barrel_air();
else assert(false, "component must be combined, magazine, or barrel");
