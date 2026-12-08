// Shared chamber/barrel dimensions in millimeters. Change these here to keep
// the mouthpiece outlet and gun barrel air cross-section matched.
outer_half_width = 9;
chamber_height = 18;
chamber_wall = 1.3;
inner_corner_cut = 2.1;
inner_bottom_left_cut = 2.1;
chamber_bore_scale = 0.78;

// Shared two-dimensional air cross-section in millimeters. The vertical center
// is at chamber_height/2. It can be translated to the barrel centerline.
function chamber_air_octagon(outer_half_width=13, chamber_height=26,
                             chamber_wall=2, inner_corner_cut=3,
                             inner_bottom_left_cut=3, bore_scale=0.55) =
    let(left = -outer_half_width+chamber_wall,
        right = outer_half_width-chamber_wall,
        bottom = chamber_wall,
        top = chamber_height-chamber_wall,
        center = chamber_height/2,
        profile = [
            [left+inner_bottom_left_cut,bottom], [right-inner_corner_cut,bottom],
            [right,bottom+inner_corner_cut], [right,top-inner_corner_cut],
            [right-inner_corner_cut,top], [left+inner_corner_cut,top],
            [left,top-inner_corner_cut], [left,bottom+inner_bottom_left_cut]
        ])
    [for (p=profile) [p[0]*bore_scale, center+(p[1]-center)*bore_scale]];
