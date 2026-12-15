include <chamber_octagon.scad>

// Parametric whistle mouthpiece, dimensions in millimeters.
// +Y runs from the mouth inlet toward the octagonal chamber opening.
// +Z is up; the whistle window faces -Z. The inlet is centered in X, with its
// outer bottom flush with the chamber bottom.
// The fixed reference is air extracted from mouthpiece_one_piece.stl. It keeps
// the original windway/fipple shape; scaling parameters affect the entire air
// insert and both opening cutters together.

body_length = 45;
chamber_start = 24;
chamber_front_wall = 2;
inlet_wall = 1.5;
outer_corner_cut = 2.6;
bottom_left_cut = 2.6;
side_air_clearance = 0.75;
windway_width_scale = 1;
windway_length_scale = 1;
windway_depth_scale = 1;
epsilon = 0.5;

assert(body_length > chamber_start+chamber_front_wall && chamber_start > 0 && inlet_wall > 0 && chamber_front_wall > 0);
assert(outer_half_width > chamber_wall && chamber_height > 2*chamber_wall && side_air_clearance > 0);
assert(chamber_bore_scale > 0 && chamber_bore_scale <= 1);
assert(outer_corner_cut > 0 && bottom_left_cut > 0 && inner_corner_cut > 0 && inner_bottom_left_cut > 0);
assert(windway_width_scale > 0 && windway_length_scale > 0 && windway_depth_scale > 0);

// Extrude a 2D x/z profile along +Y between y0 and y1.
module along_y(y0, y1) {
    translate([0,y1,0]) rotate([90,0,0])
        linear_extrude(height=y1-y0, convexity=10) children();
}

module outer_profile() {
    polygon([
        [-outer_half_width+bottom_left_cut,0], [outer_half_width-outer_corner_cut,0],
        [outer_half_width,outer_corner_cut],
        [outer_half_width,chamber_height-outer_corner_cut],
        [outer_half_width-outer_corner_cut,chamber_height],
        [-outer_half_width+outer_corner_cut,chamber_height],
        [-outer_half_width,chamber_height-outer_corner_cut],
        [-outer_half_width,bottom_left_cut]
    ]);
}

module inner_profile() {
    polygon(chamber_air_octagon(outer_half_width, chamber_height, chamber_wall,
                                inner_corner_cut, inner_bottom_left_cut,
                                chamber_bore_scale));
}

// Preserved opening outlines after reorienting the reference windway:
// inlet: original (y,z) -> (x,z) = (z-13,y);
// window: original (x,z) -> (x,y) = (z-13,x).
module original_windway_with_openings() {
    scale([windway_width_scale,windway_length_scale,windway_depth_scale]) {
        // The reference also contains a thin strip of the original chamber.
        // Before the new chamber begins, retain only the lower windway so the
        // front of the chamber does not acquire an unintended second opening.
        intersection() {
            import("assets/mouthpiece_windway_air_reference.stl", convexity=10);
            union() {
                translate([-100,-epsilon,-100])
                    cube([200,(chamber_start+chamber_front_wall)/windway_length_scale+2*epsilon,104.8]);
                translate([-100,(chamber_start+chamber_front_wall)/windway_length_scale-epsilon,-100])
                    cube([200,200,200]);
            }
        }
        along_y(-epsilon, 0.25)
            polygon([[-4,1.6],[-4,2.6],[4,2.6],[4.5,2.1],[4,1.6]]);
        translate([0,0,-epsilon]) linear_extrude(height=0.75, convexity=10)
            polygon([[-4,28],[4.5,28],[6.5,30],[3.5,33],[-4,33]]);
    }
}

// The reference inlet outline spans X=-4..4.5; shift its midpoint to X=0.
inlet_offset_x = -0.25*windway_width_scale;

difference() {
    union() {
        // Keep the octagonal body only around the actual chamber.
        along_y(chamber_start,body_length) outer_profile();
        // Surround the inlet passage with a small rectangular sleeve. It
        // overlaps the chamber body to avoid a coincident joint.
        translate([inlet_offset_x-4*windway_width_scale-inlet_wall, 0, 0])
            cube([8.5*windway_width_scale+2*inlet_wall,
                  chamber_start+epsilon,
                  2.6*windway_depth_scale+inlet_wall]);
    }
    along_y(chamber_start+chamber_front_wall,body_length+epsilon) inner_profile();
    // Trim the part of the reference chamber that would cut through an
    // octagon side wall. The default inlet and bottom window remain inside
    // this bound, preserving their original outlines.
    intersection() {
        translate([inlet_offset_x,0,0]) original_windway_with_openings();
        translate([-outer_half_width+side_air_clearance,-2,-2])
            cube([2*(outer_half_width-side_air_clearance),body_length+4,chamber_height+4]);
    }
    // Join the preserved fipple air to the smaller barrel-matched chamber,
    // downstream of the window, without changing either opening outline.
    bore_bottom = chamber_height/2+(chamber_wall-chamber_height/2)*chamber_bore_scale;
    if (bore_bottom > 5.1)
        translate([-4,34,4.9]) cube([8,3,bore_bottom-4.4]);
}
