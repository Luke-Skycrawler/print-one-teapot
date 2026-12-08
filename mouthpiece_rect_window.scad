include <chamber_octagon.scad>

// Whistle mouthpiece, dimensions in mm. +Y points from the mouth inlet into
// the chamber, +Z is up, and the rectangular sound window opens toward -Z.
// This version uses analytic CSG for the air passages, not a reference mesh.

body_length = 45;
chamber_start = 24;
chamber_front_wall = 2;
outer_corner_cut = 2.6;
inlet_wall = 1.5;
windway_width = 8.5;
windway_bottom = 1.6;
windway_height = 1;
inlet_end_chamfer = 0.5;
window_width = 7.5;
window_length = 5;
window_start = 28;
labium_ramp_length = 2;
epsilon = 0.2;

bore_bottom = chamber_height/2+(chamber_wall-chamber_height/2)*chamber_bore_scale;
window_height = max(bore_bottom+epsilon, windway_bottom+windway_height+epsilon);
assert(chamber_start > 0 && chamber_front_wall > 0);
assert(body_length > max(chamber_start+chamber_front_wall,
                         window_start+window_length+labium_ramp_length));
assert(windway_width > 0 && windway_height > 0 && inlet_wall > 0);
assert(inlet_end_chamfer >= 0 && inlet_end_chamfer < windway_width);
assert(window_width > 0 && window_length > 0 && labium_ramp_length > 0);
assert(window_length > labium_ramp_length);
assert(window_width/2 < outer_half_width-outer_corner_cut);
assert(chamber_bore_scale > 0 && chamber_bore_scale <= 1);
assert(window_width <= 2*(outer_half_width-chamber_wall-inner_corner_cut)*chamber_bore_scale,
       "window must fit within the bottom flat of the interior octagon");

module along_y(y0,y1) {
    translate([0,y1,0]) rotate([90,0,0])
        linear_extrude(height=y1-y0, convexity=10) children();
}

module outside_octagon() {
    polygon([
        [-outer_half_width+outer_corner_cut,0], [outer_half_width-outer_corner_cut,0],
        [outer_half_width,outer_corner_cut],
        [outer_half_width,chamber_height-outer_corner_cut],
        [outer_half_width-outer_corner_cut,chamber_height],
        [-outer_half_width+outer_corner_cut,chamber_height],
        [-outer_half_width,chamber_height-outer_corner_cut],
        [-outer_half_width,outer_corner_cut]
    ]);
}

module inlet_profile() {
    // Same five-sided mouth inlet profile as the original, centered in X.
    polygon([
        [-windway_width/2,windway_bottom],
        [-windway_width/2,windway_bottom+windway_height],
        [windway_width/2-inlet_end_chamfer,windway_bottom+windway_height],
        [windway_width/2,windway_bottom+windway_height/2],
        [windway_width/2-inlet_end_chamfer,windway_bottom]
    ]);
}

difference() {
    union() {
        along_y(chamber_start,body_length) outside_octagon();
        translate([-windway_width/2-inlet_wall,0,0])
            cube([windway_width+2*inlet_wall, chamber_start+epsilon,
                  windway_bottom+windway_height+inlet_wall]);
    }
    // Octagonal outlet, shared with gun_interior_parametric.scad.
    along_y(chamber_start+chamber_front_wall,body_length+epsilon)
        polygon(chamber_air_octagon(outer_half_width,chamber_height,chamber_wall,
                                    inner_corner_cut,inner_bottom_left_cut,
                                    chamber_bore_scale));
    // Straight windway feeds into the window while retaining its inlet outline.
    along_y(-epsilon,window_start+epsilon) inlet_profile();
    // Rectangular opening on the bottom, overlapping both windway and chamber.
    translate([-window_width/2,window_start,-epsilon])
        cube([window_width,window_length-labium_ramp_length,window_height+epsilon]);
    // Remove the lower-left triangle in the Y-Z view, leaving material on
    // the upper-right side of the descending lip. The cutter extends through
    // the bottom surface so no thin ledge remains below the lip.
    multmatrix([[0,0,1,-window_width/2], [1,0,0,0], [0,1,0,0], [0,0,0,1]])
        linear_extrude(height=window_width, convexity=10)
            polygon([[window_start+window_length-labium_ramp_length,-epsilon],
                     [window_start+window_length+epsilon*labium_ramp_length/window_height,-epsilon],
                     [window_start+window_length-labium_ramp_length,window_height]]);
}
