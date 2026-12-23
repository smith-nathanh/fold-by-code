"""Depth-only grasp proposal for the left basket. No simulator state access."""
import numpy as np


def pick(view, *, shallow=False):
    overhead = view["cameras"][0]
    # Rasterize the visible surface into 3 mm cells in basket coordinates.
    u, v = np.meshgrid(np.arange(0, 480), np.arange(240, 720))
    p = overhead.points(u, v).reshape(-1, 3)
    p = p[np.isfinite(p).all(axis=1) & (p[:, 2] > .016) & (p[:, 2] < .115)]
    center = np.array([-.62, -.15])
    p = p[(abs(p[:, :2]-center) < [.16, .18]).all(axis=1)]
    if not len(p):
        raise ValueError("no visible fabric in basket")
    grid = np.zeros((129, 129))
    ij = np.rint((p[:, :2]-center)/.003).astype(int)+64
    np.maximum.at(grid, tuple(ij.T), p[:, 2])
    summed = np.pad(grid, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    i, j = np.mgrid[34:95, 34:95]

    def patch(x):
        l, r = x-3, x+4
        a, b = j-4, j+5
        return (summed[r,b]-summed[l,b]-summed[r,a]+summed[l,a])/63

    high = patch(i)
    # Leave room for open pads on each side of a peak.
    score = high+.35*(high-np.maximum(patch(i-14), patch(i+14)))
    score -= .00018*np.hypot(i-64, j-64)
    x, y = center[0]+(i-64)*.003, center[1]+(j-64)*.003
    score[np.hypot(x+.35, y+.30) > .39] = -np.inf
    best = np.unravel_index(np.argmax(score), score.shape)
    return float(x[best]), float(y[best]), float(np.clip(high[best]-(.004 if shallow else .026), .032, .070))


def transfer(view, *, shallow=False):
    x, y, z = pick(view, shallow=shallow)
    right = view["command"][1].copy()

    def move(seconds, x, y, z, gap):
        yaw = np.arctan2(-.35-x, y+.30)
        return seconds, np.array([[x, y, z, gap, yaw], right])

    approach = .064 if shallow else .095
    return [move(1.4, x, y, .24, approach), move(1., x, y, z, approach),
            move(.7, x, y, z, .012), move(1.5, x, y, .32, .012),
            move(.3, x, y, .32, .012), move(2.3, -.12, -.07, .32, .012),
            move(1.4, -.12, -.07, .08, .012), move(.6, -.12, -.07, .08, .095),
            move(.8, -.12, -.07, .20, .095)]


def edge_transfer(view, *, squeeze=False, release=.08):
    """Approach across the local depth gradient and gather the exposed edge."""
    camera = view["cameras"][0]
    x, y, _ = pick(view, shallow=True)
    u, v = np.meshgrid(np.arange(480), np.arange(240, 720))
    p = camera.points(u, v).reshape(-1, 3)
    r = p[:, :2] - [x, y]
    local = (np.linalg.norm(r, axis=1) < .038) & (p[:, 2] < .11)
    gradient = np.linalg.lstsq(r[local], p[local, 2]-p[local, 2].mean(), rcond=None)[0]
    angle = float(np.arctan2(gradient[1], gradient[0]))
    if abs(angle) > np.pi/2:
        angle -= np.sign(angle)*np.pi
    angle = np.clip(angle, -.5, .5)
    crest = np.percentile(p[local, 2], 95)
    z = np.clip(crest-.014, .032, .072)
    right = view["command"][1]

    def command(duration, a, b, height, gap):
        yaw = np.clip(np.arctan2(-.35-a, b+.30)-angle, -2., 2.)
        return duration, np.array([[a, b, height, gap, yaw], right])

    carry = .001 if squeeze else .005
    return [command(1.4, x, y, .24, .074), command(1., x, y, z, .074),
            command(.7, x, y, z, .005), command(1.5, x, y, .32, carry),
            command(.3, x, y, .32, carry), command(2.3, -.12, -.07, .32, carry),
            command(1.4, -.12, -.07, release, carry), command(.6, -.12, -.07, release, .095),
            command(.8, -.12, -.07, release+.12, .095)]


def clear_view(view):
    """Expose the central table to the overhead camera before estimating layout."""
    target = view["command"].copy()
    target[0] = [-.32, .03, .27, .095, 0.]
    target[1] = [.35, .01, .24, .095, 0.]
    return [(1.5, target)]


def work_surface(view):
    """Visible material above the central table, in world coordinates."""
    camera = view["cameras"][0]
    u, v = np.meshgrid(np.arange(320, 960), np.arange(100, 620))
    cloud = camera.points(u, v).reshape(-1, 3)
    # Reject mount, basket and hovering hands. Park before perception.
    valid = ((abs(cloud[:, :2]) < [.298, .343]).all(axis=1)
             & (cloud[:, 2] > .002) & (cloud[:, 2] < .16))
    cloud = cloud[valid]
    if len(cloud) < 400:
        raise ValueError("insufficient visible cloth on the work surface")
    return cloud


def layout_estimate(view):
    """Principal direction and robust extent of the visible central footprint."""
    points = work_surface(view)
    xy = points[:, :2]
    axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    if axis[0] < 0:
        axis *= -1
    basis = np.array([axis, [-axis[1], axis[0]]])
    low, high = np.percentile(xy @ basis.T, [1., 99.], axis=0)
    return dict(center=(.5*(low+high)) @ basis, axes=basis, extent=high-low,
                height=np.percentile(points[:, 2], 99))


def open_heap(view):
    """Pull outward along table depth from two sides of a central heap."""
    layout = layout_estimate(view)
    x, y = np.clip(layout["center"], [-.005, -.115], [.045, -.080])
    start = np.clip(.39*layout["extent"][0], .081, .10)
    def move(dt, half, z):
        hands = []
        for side in (-1, 1):
            a, b = x+side*.056, y+side*half
            hands.append([a, b, z, .095, np.arctan2(side*.35-a, b+.30)])
        return dt, np.array(hands)
    return [move(1.55, start, .175), move(.85, start, .046),
            move(1.1, .178, .025), move(.55, .185, .11)]


def stretch_across(view):
    """Try a two-sided grasp across the visible heap."""
    layout = layout_estimate(view)
    x, y = np.clip(layout["center"], [-.03, -.15], [.03, -.064])
    def move(dt, span, z, gap):
        row = []
        for side in (-1, 1):
            a = x+side*span
            row.append([a, y, z, gap, np.arctan2(side*.35-a, y+.30)])
        return dt, np.array(row)
    return [move(1.4, .103, .165, .076), move(.9, .103, .026, .076),
            move(.65, .103, .026, .005), move(.5, .11, .067, .005),
            move(1., .202, .042, .005), move(.6, .202, .042, .095),
            move(.6, .202, .16, .095)]


def end_pull(view):
    """Approach a high patch toward the exit, then draw the trailing panel out."""
    camera = view["cameras"][0]
    u, v = np.meshgrid(np.arange(210, 350), np.arange(380, 545))
    p = camera.points(u, v).reshape(-1, 3)
    p = p[(p[:, 2] > .016) & (p[:, 2] < .115)
          & (abs(p[:, :2]-[-.523, -.145]) < [.018, .049]).all(axis=1)]
    if len(p) < 100:
        raise ValueError("no fabric visible near the exit")
    centre = np.median(p[p[:, 2] >= np.percentile(p[:, 2], 80), :2], axis=0)
    x, y = centre
    patch = p[np.linalg.norm(p[:, :2]-centre, axis=1) < .024]
    z = np.clip(np.percentile(patch[:, 2], 95)-.014, .032, .072)
    def move(dt, a, b, h, g):
        return dt, np.array([[a, b, h, g, np.arctan2(-.35-a, b+.30)], view["command"][1]])
    return [move(1.4, x, y, .24, .064), move(1., x, y, z, .064),
            move(.7, x, y, z, .005), move(1.5, x, y, .366, .001),
            move(.3, x, y, .366, .001), move(1.8, -.225, -.098, .373, .001),
            move(1.3, .012, -.095, .268, .001), move(1.5, .115, -.111, .052, .001),
            move(.6, .115, -.111, .052, .095), move(.8, .115, -.111, .19, .095)]


def expose_exit(view):
    target = view["command"].copy()
    target[0] = [-.145, -.06, .20, .095, -.7]
    return [(1., target)]


def anchor(view):
    """Clear the crossing arm before placing the left pads on the flat panel."""
    cmd = view["command"].copy()
    cmd[0] = [-.17, -.08, .145, .079, np.arctan2(-.18, .22)+np.pi/2]
    return [(1.55, cmd)]


def corner(view, depth=.019):
    """Pinch across a high ridge and move the exposed material toward the far corner."""
    cloud = work_surface(view)
    patch = cloud[(cloud[:, 0] > -.01) & (cloud[:, 0] < .2)]
    if not len(patch):
        raise ValueError("no visible ridge on the right")
    crest = np.percentile(patch[:, 2], 99)
    x, y = np.median(patch[patch[:, 2] >= crest, :2], axis=0)
    x = np.clip(x, .035, .13)
    y = np.clip(y, -.115, -.005)
    height = np.clip(crest-depth, .018, .068)
    def move(dt, a, b, h, gap, hold):
        pair = view["command"].copy()
        pair[0, 2] = hold
        pair[1] = [a, b, h, gap, np.arctan2(.35-a, b+.30)-np.pi/2]
        return dt, pair
    return [move(1.35, x, y, .14, .067, .075),
            move(.7, x, y, height, .067, .016),
            move(.6, x, y, height, .005, .016),
            move(.75, x+.067, y+.024, .124, .004, .016),
            move(1.1, .246, .01, .038, .004, .016),
            move(.6, .246, .01, .038, .08, .016),
            move(.65, .246, .01, .14, .08, .145)]


def skim_corner(view):
    return corner(view, depth=.009)


def smooth(view):
    """Hold the left half still while sweeping the near-right ridge outward."""
    def move(dt, a, b, h, hold):
        pair = view["command"].copy()
        pair[0, 2] = hold
        pair[1] = [a, b, h, .056, np.arctan2(.35-a, b+.30)-np.pi/2]
        return dt, pair
    return [move(.85, .144, -.136, .092, .08), move(.6, .144, -.136, .018, .016),
            move(.95, .259, -.144, .017, .016), move(.55, .259, -.144, .12, .13)]


def tug(view):
    """Pinch the exposed near edge and tension it against the stationary pads."""
    def move(dt, a, b, h, gap, hold):
        pair = view["command"].copy()
        pair[0, 2] = hold
        pair[1] = [a, b, h, gap, np.arctan2(.35-a, b+.30)]
        return dt, pair
    return [move(1., .161, -.151, .088, .058, .066),
            move(.55, .161, -.151, .016, .058, .016),
            move(.6, .161, -.151, .016, .004, .016),
            move(.95, .254, -.179, .035, .004, .016),
            move(.55, .254, -.179, .035, .071, .016),
            move(.6, .254, -.179, .125, .071, .13)]


def rotate_panel(view):
    """Draw both open hands around the centre of the spreading area."""
    from .yam_turn import turn
    path = turn(.016, radius=.167, target=1.67)
    return [(1.15, np.array(path[0][1]))] + [
        (round(t1-t0, 6), np.array(command))
        for (t0, _), (t1, command) in zip(path, path[1:])]


def fold_near(view):
    """Estimate two points on the near edge, lift it and lay it across the far half."""
    from .yam_square import hand
    points = work_surface(view)
    points = points[(points[:, 2] < .075) & (abs(points[:, 0]) < .165)]
    if len(points) < 400:
        raise ValueError("no panel in the folding area")
    center = np.clip(np.median(points[:, 0]), -.006, .006)
    near, far = np.percentile(points[:, 1], [1., 99.])
    if far-near < .36:
        raise ValueError("panel still too short along table depth")
    picks = []
    for side in (-1, 1):
        x = center+side*.108
        strip = points[(abs(points[:, 0]-x) < .023) & (points[:, 1] < near+.06)]
        edge = np.percentile(strip[:, 1], 4) if len(strip) > 100 else near
        picks.append((side, x, np.clip(edge+.012, -.325, -.234)))
    target = np.clip(far-.032, .075, .132)
    def move(dt, progress, z, gap):
        return dt, np.array([hand(s, x, y+(target-y)*progress, z, gap, True)
                             for s, x, y in picks])
    return [move(.9, .41, .16, .088), move(1.6, .16, .156, .066),
            move(.75, .0, .083, .066), move(.6, .0, .016, .066),
            move(.7, .0, .016, .005), move(.9, .14, .13, .005),
            move(1., .48, .191, .005), move(1.1, .86, .11, .005),
            move(.8, 1., .039, .005), move(.6, 1., .039, .070),
            move(.6, 1., .13, .070)]


def fold_ready(view):
    return [(1.2, np.array([[-.235, -.148, .17, .082, .53],
                            [.235, -.028, .17, .082, -.82]]))]


def center_turn(view):
    """Recenter the towel as the open pads turn it into the folding area."""
    points = work_surface(view)
    flat = points[points[:, 2] < .032, :2]
    if len(flat) < 400:
        raise ValueError("no visible flat patch")
    lo, hi = np.percentile(flat, [.5, 99.5], axis=0)
    origin = np.clip((lo+hi)/2, [-.02, -.09], [.072, -.055])
    def frame(dt, u, h):
        cx, cy = (1.-u)*origin+u*np.array([.012, -.094])
        angle = 1.67*u
        pair = []
        for side in (-1, 1):
            x = cx+side*.17*np.cos(angle)
            y = cy+side*.17*np.sin(angle)
            yaw = np.arctan2(side*.35-x, .30+y)+np.pi/2-angle
            pair.append([x, y, h, .055, np.clip(yaw, -2.07, 2.07)])
        return dt, np.array(pair)
    return [frame(1.15, 0., .115), frame(.7, 0., .016)] + [
        frame(.52, u, .016) for u in np.linspace(.2, 1., 5)] + [frame(.7, 1., .108)]


def take_crease(view, offset=.074, height=.017):
    """Measure the near folded edge before pulling it toward the output bay."""
    points = work_surface(view)
    points = points[(points[:, 2] < .09) & (abs(points[:, 0]) < .177)]
    if len(points) < 400:
        raise ValueError("no folded panel visible")
    cx = np.percentile(points[:, 0], [1., 99.]).mean()
    x = np.clip(cx+offset, .042, .098)
    strip = points[abs(points[:, 0]-x) < .018]
    if len(strip) < 60:
        raise ValueError("cannot find folded edge")
    edge = np.percentile(strip[:, 1], 2)
    y = np.clip(edge+.002, -.14, .018)
    def move(dt, a, b, h, gap):
        right = [a, b, h, gap, min(2.045, np.arctan2(.35-a, .30+b)+1.18)]
        return dt, np.array([[-.32, .03, .23, .095, 0.], right])
    return [move(1.45, x, y, .12, .061), move(.7, x, y, height, .061),
            move(.7, x, y, height, .003), move(.6, x, y, .049, .002),
            move(4., .735, -.19, .049, .002), move(.7, .735, -.19, .036, .069),
            move(.6, .735, -.19, .14, .069)]


def inside_crease(view):
    return take_crease(view, offset=.055, height=.022)


def fold_corners(view):
    """Find the near corners separately, including a possible skew across the table."""
    from .yam_square import hand
    p = work_surface(view)
    p = p[(p[:, 2] < .06) & (abs(p[:, 0]) < .17)]
    corners = []
    for side in (-1, 1):
        strip = p[(side*p[:, 0] > .04) & (p[:, 1] < -.24)]
        if len(strip) < 80:
            raise ValueError("near corner not visible")
        x = np.percentile(side*strip[:, 0], 99)
        edge = strip[side*strip[:, 0] > x-.023, 1]
        corners.append((side*x, np.percentile(edge, 4)+.014))
    mid = np.clip(np.mean(corners, axis=0)[0]-.005, -.036, .01)
    far = np.clip(np.percentile(p[:, 1], 99)-.023, .088, .132)
    def move(dt, progress, z, gap, width):
        pair = []
        for side, (_, near) in zip((-1, 1), corners):
            y = (1-progress)*near + progress*far
            x = mid*(1-progress) + side*width
            pair.append(hand(side, x, y, z, gap, True))
        return dt, np.array(pair)
    return [move(1.7, .12, .138, .064, .111), move(.82, 0., .016, .064, .102),
            move(.7, 0., .016, .005, .102), move(.85, .115, .117, .005, .111),
            move(1.1, .46, .18, .005, .112), move(1.05, .85, .106, .005, .112),
            move(.8, 1., .038, .005, .112), move(.6, 1., .038, .07, .112),
            move(.6, 1., .13, .07, .112)]


def inset_corners(view):
    """Seat the left fingers a little farther onto the panel before closure."""
    from .yam_square import hand
    plan = fold_corners(view)
    for _, target in plan[1:3]:
        x, y, _, gap, _ = target[0]
        target[0] = hand(-1, x+.004, y+.005, .015, gap, True)
        target[1, 2] = .015
    return plan


def soft_crease(view):
    """Take less fabric into the jaws and let the table support most of the weight."""
    plan = inside_crease(view)
    for _, target in plan[:2]:
        target[1, 3] = .048
    for _, target in plan[2:5]:
        target[1, 3] = .008
    for _, target in plan[3:5]:
        target[1, 2] = .039
    return plan


def high_crease(view):
    """Avoid pressing a folded ridge all the way down to the table."""
    plan = take_crease(view, offset=.055, height=.035)
    for _, target in plan[4:]:
        target[1, 0] = .752
        target[1, 4] = np.arctan2(.35-.752, .11)+1.18
    return plan


def press_fold(view):
    """Sweep toward the bunched corner with the opposite side held in place."""
    from .yam_square import hand
    def move(dt, x, y, z, hold):
        return dt, np.array([hand(-1, -.137, .055, hold, .094, False),
                             hand(1, x, y, z, .058, False)])
    return [move(1.05, .081, .022, .119, .109), move(.68, .081, .022, .029, .024),
            move(.94, .131, -.068, .022, .024), move(.63, .131, -.068, .12, .12)]


def stagger_corners(view):
    """Keep the wrist camera housings separated under fingertip load."""
    from .yam_square import hand
    plan = inset_corners(view)
    for _, target in plan[1:3]:
        for i, side in enumerate((-1, 1)):
            x, y, z, gap, _ = target[i]
            target[i] = hand(side, x+side*.001, y-side*.003, z, gap, True)
    return plan


def wide_corners(view):
    """Reduce pad loading during closure and add lateral wrist clearance."""
    from .yam_square import hand
    plan = inset_corners(view)
    for _, target in plan[1:3]:
        for i, side in enumerate((-1, 1)):
            x, y, _, gap, _ = target[i]
            target[i] = hand(side, x+side*.002, y, .016, gap, True)
    return plan


def outer_crease(view):
    """Catch the outer end of the crease and draw the folded bundle into the bay."""
    plan = take_crease(view, offset=.075, height=.018)
    for _, target in plan[4:]:
        target[1, 0] = .75
        target[1, 4] = np.arctan2(.35-.75, .11)+1.18
    return plan


def shallow_crease(view):
    """Seat just the edge of the fold and allow extra room for its trailing corner."""
    plan = take_crease(view, offset=.075, height=.024)
    for _, target in plan[:2]:
        target[1, 3] = .052
    for _, target in plan[4:]:
        target[1, 0] = .769
        target[1, 4] = np.arctan2(.35-.769, .11)+1.18
    return plan


def slide_bundle(view, *, height=.023, span=.06):
    """Use both fingertip pads on the folded surface without pinching the crease."""
    p = work_surface(view)
    p = p[(p[:, 2] < .09) & (abs(p[:, 0]) < .177)]
    if len(p) < 400:
        raise ValueError("no folded panel visible")
    cx, cy = np.percentile(p[:, :2], [1., 99.], axis=0).mean(axis=0)
    def move(dt, a, b, h):
        right = [a, b, h, span, np.arctan2(.35-a, .30+b)]
        return dt, np.array([[-.32, .03, .23, .095, 0.], right])
    return [move(1.4, cx+.04, cy, .12), move(.8, cx+.04, cy, height),
            move(4., .66, -.15, height), move(.8, .66, -.15, .14)]


def lip_crease(view, *, offset=.066, outward=.009, height=.019):
    """Close just outside the ridge to capture fewer layers at once."""
    plan = take_crease(view, offset=offset, height=height)
    for _, target in plan[:4]:
        target[1, 1] -= outward
    for _, target in plan[4:]:
        target[1, 0] = .757
        target[1, 4] = np.arctan2(.35-.757, .11)+1.18
    return plan


def side_crease(view, *, inset=.013, shift=0., height=.019):
    """Pinch across the right-hand side."""
    p = work_surface(view)
    p = p[(p[:, 2] < .09) & (abs(p[:, 0]) < .177)]
    if len(p) < 400:
        raise ValueError("folded panel obscured")
    y = np.mean(np.percentile(p[:, 1], [2., 98.]))+shift
    strip = p[abs(p[:, 1]-y) < .02]
    if len(strip) < 60:
        raise ValueError("side edge not visible")
    x = np.percentile(strip[:, 0], 98)-inset
    def move(dt, a, b, h, gap):
        right = [a, b, h, gap, np.arctan2(.35-a, .30+b)]
        return dt, np.array([[-.32, .03, .23, .095, 0.], right])
    return [move(1.35, x, y, .12, .052), move(.7, x, y, height, .052),
            move(.7, x, y, height, .004), move(.6, x, y, .042, .002),
            move(4., .746, -.15, .042, .002), move(.7, .746, -.15, .037, .068),
            move(.6, .746, -.15, .14, .068)]


def narrow_crease(view, *, offset=.075, height=.018, opening=.039):
    """Close around a smaller patch at the crease before sliding."""
    plan = take_crease(view, offset=offset, height=height)
    for _, target in plan[:2]:
        target[1, 3] = opening
    for _, target in plan[4:]:
        target[1, 0] = .768
        target[1, 4] = np.arctan2(.35-.768, .11)+1.18
    return plan


def draw_fold(view):
    """Maintain tension longer before laying the top layer down."""
    from .yam_square import hand
    plan = wide_corners(view)
    for j, (_, target) in enumerate(plan[5:]):
        for i, side in enumerate((-1, 1)):
            x, y, z, gap, _ = target[i]
            target[i] = hand(side, x+.006*side, y+(.011 if not j else .024),
                             .033 if j in (1, 2) else z, gap, True)
    return plan
