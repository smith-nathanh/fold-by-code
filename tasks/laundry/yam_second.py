"""Depth-guided stages for sewn garments and stack recovery on the development load."""
import numpy as np


def side_pick(view, inset=.012, depth=.007):
    camera = view["cameras"][0]
    u, v = np.meshgrid(np.arange(215, 340), np.arange(425, 540))
    p = camera.points(u, v).reshape(-1, 3)
    # The leg extends beyond the layer below in this development load.
    p = p[(abs(p[:, 1]+.177) < .02) & (p[:, 0] > -.59) & (p[:, 0] < -.46)
          & (p[:, 2] > .014) & (p[:, 2] < .083)]
    if len(p) < 100:
        raise ValueError("no exposed patch toward basket exit")
    boundary = np.percentile(p[:, 0], 99.)
    rim = p[p[:, 0] > boundary-.024]
    x = np.clip(boundary-inset, -.56, -.507)
    y = np.median(rim[:, 1])
    z = np.clip(np.percentile(rim[:, 2], 80)-depth, .026, .052)
    return x, y, z


def leg_transfer(view, *, inset=.012, depth=.007, shift=0., lower=0., carry=.002):
    x, y, z = side_pick(view, inset, depth)
    def move(dt, a, b, h, g):
        return dt, np.array([[a, b, h, g, np.arctan2(-.35-a, b+.30)],
                             [.35, .01, .24, .095, 0.]])
    approach = move(1.4, x, y, .225, .052)
    x -= shift
    z -= lower
    return [approach, move(1., x, y, z, .052),
            move(.7, x, y, z, .005), move(1.5, x, y, .335, carry),
            move(.3, x, y, .335, carry), move(1.8, -.203, -.146, .34, carry),
            move(1.15, -.063, -.136, .179, carry), move(1.25, .093, -.143, .048, carry),
            move(.6, .093, -.143, .048, .076), move(.8, .093, -.143, .18, .09)]


def gather_leg(view):
    return leg_transfer(view, shift=.012, lower=.001, carry=.001)


def clamp_leg(view):
    return leg_transfer(view, shift=.005, lower=.002, carry=0.)


def spread_waist(view):
    """Hold the trailing leg and brush the ridged waistband out along the table."""
    from .yam_square import hand
    def move(dt, x, y, z, hold):
        return dt, np.array([hand(-1, -.082, -.239, hold, .043, False),
                             hand(1, x, y, z, .063, True)])
    return [move(1.7, .027, -.117, .118, .118), move(.75, .027, -.117, .031, .025),
            move(.98, .082, -.047, .029, .025), move(.7, .082, -.047, .13, .13)]


def fold_leg(view, *, height=.021, inset=.012, pinch=.006):
    """Locate the outer seam near the left hip, then bring it over the right."""
    from .yam_policy import work_surface
    p = work_surface(view)
    p = p[p[:, 2] < .075]
    if len(p) < 400:
        raise ValueError("need a visible panel for the side fold")
    mid = np.percentile(p[:, :2], [1., 99.], axis=0).mean(axis=0)
    y = mid[1]-.034
    strip = p[np.abs(p[:, 1]-y) < .016]
    if len(strip) < 100:
        raise ValueError("side seam is occluded")
    x = np.percentile(strip[:, 0], 1)+inset
    def move(dt, progress, z, gap):
        a, b = [x, y] + (mid-[x, y])*progress*2
        return dt, np.array([[a, b, z, gap, np.arctan2(-.35-a, b+.30)-.25],
                             [.35, .01, .24, .095, 0.]])
    return [move(1.25, 0., .12, .062), move(.8, 0., height, .062),
            move(.7, 0., height, pinch), move(.7, .12, .084, pinch),
            move(.7, .515, .115, pinch), move(.7, .90, .083, pinch),
            move(.4, .97, .056, pinch), move(.6, .97, .056, .075),
            move(.7, .97, .14, .075)]


def shirt_transfer(view):
    """Pinch across the exposed torso seam and give the sleeves room to hang."""
    plan = leg_transfer(view, inset=.015, lower=.001, carry=.001)
    for _, target in plan[3:6]:
        target[0, 2] = .365
    return plan


def sleeve_transfer(view):
    """Reach toward the cuff so that the sleeve trails less on landing."""
    camera = view["cameras"][0]
    u, v = np.meshgrid(np.arange(215, 340), np.arange(340, 490))
    p = camera.points(u, v).reshape(-1, 3)
    patch = p[(abs(p[:, 1]+.087) < .021) & (abs(p[:, 0]+.507) < .025)
              & (p[:, 2] > .014) & (p[:, 2] < .055)]
    if len(patch) < 120:
        raise ValueError("sleeve not visible")
    x, y = np.median(patch[:, :2], axis=0)
    z = np.clip(np.percentile(patch[:, 2], 85)-.002, .025, .04)
    plan = shirt_transfer(view)
    for i, (_, target) in enumerate(plan[:5]):
        target[0, [0, 1, 4]] = [x, y, np.arctan2(-.35-x, y+.3)]
        if i in (1, 2):
            target[0, 2] = z
    return plan


def extend_panel(view):
    """Draw the waistband away from the opposite hem with both grippers."""
    from .yam_square import hand
    def move(dt, x, y, z, gap):
        return dt, np.array([hand(-1, -.081, -.208-y, z, gap, True),
                             hand(1, x, -.062+y, z, gap, True)])
    return [move(1.6, .045, 0., .132, .061), move(.75, .045, 0., .027, .061),
            move(.7, .045, 0., .027, .009), move(.65, .061, .013, .062, .009),
            move(.85, .091, .038, .044, .009), move(.65, .091, .038, .044, .072),
            move(.65, .091, .038, .13, .072)]


def ease_panel(view):
    """Release before stretching the panel tight between the hands."""
    plan = extend_panel(view)
    for _, target in plan[4:]:
        target[0, 1] += .010
        target[1, :2] -= [.006, .010]
    return plan


def lift_side(view):
    return fold_leg(view, height=.031, inset=.006, pinch=.010)


def deliver_panel(view, *, height=.027, inset=.018):
    """Grasp a lateral fold, lift above the previous item, release and withdraw."""
    from .yam_policy import work_surface
    p = work_surface(view)
    p = p[p[:, 2] < .095]
    if len(p) < 400:
        raise ValueError("folded item not visible")
    y = np.mean(np.percentile(p[:, 1], [2., 98.]))
    edge = p[abs(p[:, 1]-y) < .025, 0]
    if len(edge) < 100:
        raise ValueError("cannot see the folded edge")
    x = np.clip(np.percentile(edge, 2)+inset, -.039, .10)
    y = np.clip(y, -.225, -.062)

    def move(dt, a, b, z, gap):
        right = [a, b, z, gap, np.arctan2(.35-a, .30+b)]
        return dt, np.array([[-.32, .03, .27, .095, 0.], right])
    return [move(1.65, x, y, .14, .063), move(.82, x, y, height, .063),
            move(.72, x, y, height, .005), move(1., x, y, .205, .003),
            move(3.5, .648, -.144, .205, .003), move(.84, .648, -.144, .108, .003),
            move(.65, .648, -.144, .108, .082), move(.8, .648, -.144, .22, .082)]


def high_stack(view):
    """Keep hanging fabric above the existing stack until the final descent."""
    plan = deliver_panel(view)
    for _, target in plan[3:5]:
        target[1, 2] = .27
    for _, target in plan[4:]:
        target[1, [0, 1, 4]] = [.668, -.156, np.arctan2(.35-.668, .30-.156)]
    for _, target in plan[5:7]:
        target[1, 2] = .137
    return plan


def unfold_hem(view):
    """Hold the right shoulder while drawing the bunched hem toward the mounts."""
    from .yam_policy import work_surface
    from .yam_square import hand
    p = work_surface(view)
    strip = p[(p[:, 1] < -.163) & (abs(p[:, 0]+.044) < .060) & (p[:, 2] < .085)]
    if len(strip) < 80:
        raise ValueError("hem not visible")
    top = strip[strip[:, 2] >= np.percentile(strip[:, 2], 90)]
    x, y, z = np.median(top, axis=0)
    x = np.clip(x, -.088, -.043)
    z = np.clip(z-.016, .025, .049)
    def move(dt, a, b, h, gap, right):
        return dt, np.array([hand(-1, a, b, h, gap, True),
                             hand(1, .149, -.087, right, .073, False)])
    return [move(1.4, x, y, .12, .064, .12), move(.8, x, y, z, .064, .026),
            move(.7, x, y, z, .008, .026), move(.65, x, y-.015, .086, .006, .026),
            move(1., x-.053, -.287, .048, .006, .026),
            move(.65, x-.053, -.287, .048, .068, .026),
            move(.72, x-.053, -.287, .13, .068, .14)]


def fold_shirt(view, *, height=.022, pinch=.007):
    """Carry the exposed side seam diagonally across the body."""
    from .yam_policy import work_surface
    p = work_surface(view)
    p = p[p[:, 2] < .085]
    if len(p) < 500:
        raise ValueError("need a visible shirt")
    center = np.median(p[:, :2], axis=0)
    across = np.array([.8, -.6])
    down = np.array([-.6, -.8])
    local = p[:, :2]-center
    strip = local[abs(local@down+.014) < .014]
    if len(strip) < 100:
        raise ValueError("seam not visible")
    half = np.clip(-np.percentile(strip@across, 1)-.01, .064, .10)
    def move(dt, span, z, gap):
        a, b = center + span*half*across - .014*down
        yaw = np.arctan2(-.35-a, b+.30)+.644
        return dt, np.array([[a, b, z, gap, yaw], [.35, .01, .24, .095, 0.]])
    return [move(1.5, -1., .14, .063), move(.8, -1., height, .063),
            move(.7, -1., height, pinch), move(.7, -.72, .085, pinch),
            move(.7, .02, .129, pinch), move(.75, .85, .086, pinch),
            move(.48, .97, .054, pinch), move(.62, .97, .054, .075),
            move(.7, .97, .14, .075)]


def open_collar(view, *, bias=0., lower=.013):
    """Draw a high neckline away from the hem to unroll the folded torso."""
    from .yam_policy import work_surface
    from .yam_square import hand
    p = work_surface(view)
    strip = p[(p[:, 0] < .013) & (p[:, 0] > -.12) & (p[:, 2] < .13)]
    if len(strip) < 180:
        raise ValueError("need a visible upper edge")
    high = strip[strip[:, 2] >= np.percentile(strip[:, 2], 97)]
    x, y, z = np.median(high, axis=0)
    x = np.clip(x+bias, -.10, .01)
    z = np.clip(z-lower, .036, .096)
    def move(dt, a, b, h, gap):
        return dt, np.array([hand(-1, a, b, h, gap, True), [.35, .01, .24, .095, 0.]])
    return [move(1.55, x, y, .155, .064), move(.75, x, y, z, .064),
            move(.65, x, y, z, .006), move(.7, x, y+.019, .165, .005),
            move(1.3, x+.040, .032, .079, .005), move(.6, x+.040, .032, .068, .081),
            move(.7, x+.040, .032, .168, .089)]


def seam_fold(view, *, height=.018, along=0., pinch=.006):
    """Estimate the hem angle from depth and carry a side over its mirror."""
    from .yam_policy import work_surface
    p = work_surface(view)
    p = p[p[:, 2] < .067, :2]
    if len(p) < 600:
        raise ValueError("need an exposed hem")
    mid_x = np.median(p[:, 0])
    ends = []
    for x in np.linspace(mid_x-.062, mid_x+.062, 12):
        row = p[abs(p[:, 0]-x) < .006, 1]
        if len(row) >= 35:
            ends.append((x, np.percentile(row, 2)))
    if len(ends) < 6:
        raise ValueError("insufficient hem measurements")
    a, b = np.polyfit(*np.asarray(ends).T, 1)
    angle = np.clip(np.arctan(a), -.62, .62)
    across = np.array([np.cos(angle), np.sin(angle)])
    up = np.array([-across[1], across[0]])
    origin = np.array([mid_x, mid_x*a+b])
    xy = p-origin
    torso = xy[(xy@up > .026) & (xy@up < .128)]@across
    if len(torso) < 200:
        raise ValueError("torso not visible")
    left, right = np.percentile(torso, [1., 99.])
    half = np.clip(.5*(right-left)-.007, .070, .096)
    center = origin+.5*(left+right)*across+(.116+along)*up
    def move(dt, span, z, g):
        x, y = center + span*half*across
        return dt, np.array([[x, y, z, g, np.arctan2(-.35-x, y+.30)-angle],
                             [.35, .01, .24, .095, 0.]])
    return [move(1.5, -1., .126, .061), move(.8, -1., height, .061),
            move(.72, -1., height, pinch), move(.7, -.73, .086, pinch),
            move(.72, .01, .118, pinch), move(.73, .85, .082, pinch),
            move(.43, .95, .054, pinch), move(.65, .95, .054, .076),
            move(.7, .95, .14, .076)]


def brush_sleeves(view):
    """Brush both shoulders outward from a spread neckline."""
    from .yam_square import hand
    def move(dt, x, y, z):
        return dt, np.array([hand(s, s*x, y-.018*s, z, .073, False) for s in (-1, 1)])
    return [move(1.65, .118, -.005, .135), move(.8, .118, -.005, .029),
            move(.9, .180, .016, .023), move(.7, .180, .016, .129)]


def top_stack(view):
    """Measure the pile from above to set the final carry and release heights."""
    u, v = np.meshgrid(np.arange(940, 1250), np.arange(315, 640))
    p = view["cameras"][0].points(u, v).reshape(-1, 3)
    p = p[(abs(p[:, 0]-.62) < .154) & (abs(p[:, 1]+.15) < .176)
          & (p[:, 2] > .003) & (p[:, 2] < .20)]
    if len(p) < 500:
        raise ValueError("cannot see a stack to place the last item on")
    top = np.percentile(p[:, 2], 99)
    if top > .165:
        raise ValueError("pile too tall for this transfer")
    plan = deliver_panel(view, height=.024, inset=.016)
    for _, target in plan[3:5]:
        target[1, 2] = .297
    for _, target in plan[5:7]:
        target[1, 2] = top+.069
    plan[-1][1][1, 2] = .285
    return plan


def tuck_edge(view):
    """Sweep an exposed overhang back under the near side of the stack."""
    # Look just inside the edge. A hanging corner itself can sit below z=0.
    u, v = np.meshgrid(np.arange(935, 1190), np.arange(540, 624))
    p = view["cameras"][0].points(u, v).reshape(-1, 3)
    strip = p[(p[:, 1] < -.285) & (p[:, 1] > -.328) & (p[:, 0] > .51)
              & (p[:, 0] < .768) & (p[:, 2] > .003) & (p[:, 2] < .055)]
    if len(strip) < 90:
        raise ValueError("no exposed near edge")
    x = np.clip(np.percentile(strip[:, 0], 35), .514, .697)
    def move(dt, y, z):
        return dt, np.array([[-.32, .03, .27, .095, 0.],
                             [x, y, z, .064, np.arctan2(.35-x, .30+y)]])
    return [move(1.9, -.327, .16), move(.9, -.327, .018),
            move(1.1, -.244, .019), move(.85, -.244, .148)]


def grip_stack(view, *, shift=-.05, inset=.022, height=.020):
    """Close more firmly on the body, away from the open neck."""
    from .yam_policy import work_surface
    plan = top_stack(view)
    p = work_surface(view)
    y = plan[0][1][1, 1]+shift
    strip = p[(abs(p[:, 1]-y) < .013) & (p[:, 2] < .125)]
    if len(strip) < 80:
        raise ValueError("no exposed body edge")
    x = np.clip(np.percentile(strip[:, 0], 2)+inset, -.04, .10)
    for _, target in plan[:4]:
        target[1, [0, 1, 4]] = [x, y, np.arctan2(.35-x, .30+y)]
    for _, target in plan[1:3]:
        target[1, 2] = height
    for _, target in plan[2:6]:
        target[1, 3] = .001
    return plan


def shoulder_stack(view):
    return grip_stack(view, shift=.028, inset=.041, height=.038)


def finish_tuck(view):
    """Catch the thin lip outside the near edge and sweep it onto the table."""
    plan = [(dt, view["command"].copy()) for dt in (2., .9, 1.1, .85)]
    for (_, target), y, z in zip(plan, [-.388, -.388, -.309, -.309], [.14, .016, .016, .14]):
        x = .577
        target[1] = [x, y, z, .049, np.arctan2(.35-x, y+.30)]
    return plan


def ridge_stack(view, *, depth=.024, twist=0., width=.061):
    """Find raised fabric on the top layer and gather it above the flat panels."""
    from .yam_policy import work_surface
    plan = top_stack(view)
    p = work_surface(view)
    if len(p) < 180:
        raise ValueError("cannot see a sleeve ridge")
    high = p[p[:, 2] > np.percentile(p[:, 2], 94)]
    x, y, z = np.median(high, axis=0)
    for _, target in plan[:4]:
        target[1, [0, 1, 4]] = [x, y, np.arctan2(.35-x, .30+y)+twist]
    for _, target in plan[:2]:
        target[1, 3] = width
    for _, target in plan[1:3]:
        target[1, 2] = np.clip(z-depth, .021, .074)
    for _, target in plan[2:6]:
        target[1, 3] = .001
    return plan


def cross_stack(view):
    return ridge_stack(view, twist=-1.48, depth=.031, width=.074)


def bundle_stack(view):
    """Lift a deeper pinch vertically until the hanging panel clears the stack."""
    plan = ridge_stack(view, depth=.043, width=.085)
    for _, target in plan[3:5]:
        target[1, 2] = .351
    return plan


def torso_stack(view):
    return grip_stack(view, shift=-.063, height=.025, inset=.048)


def square_stack(view):
    """Guide a protruding layer inward from the left side of the output bay."""
    def move(dt, x, z):
        target = view["command"].copy()
        target[1] = [x, -.046, z, .058, np.arctan2(.35-x, .254)+np.pi/2]
        return dt, target
    return [move(1.75, .399, .19), move(.9, .399, .019),
            move(.93, .461, .019), move(.85, .461, .165)]


def sweep_lip(view):
    """Sweep the remaining near corner inward, below the top layer."""
    def move(dt, y, z):
        target = view["command"].copy()
        target[1] = [.583, y, z, .055, np.arctan2(-.233, .30+y)]
        return dt, target
    return [move(2.1, -.405, .184), move(.92, -.405, .0155),
            move(1.25, -.283, .0155), move(.9, -.283, .21)]


def settle_stack(view):
    """Observe the released layers for two seconds with both arms clear."""
    from .yam_policy import clear_view
    park = clear_view(view)[0][1]
    return [(1.65, park), (2., park.copy())]


def centered_stack(view):
    """Aim over the visible highest part of the existing stack."""
    plan = cross_stack(view)
    u, v = np.meshgrid(np.arange(935, 1200), np.arange(315, 588))
    p = view["cameras"][0].points(u, v).reshape(-1, 3)
    p = p[(p[:, 0] > .45) & (p[:, 0] < .78) & (p[:, 1] > -.33)
          & (p[:, 1] < .04) & (p[:, 2] > .036) & (p[:, 2] < .17)]
    if len(p) < 160:
        raise ValueError("no raised stack in the output region")
    x, y = np.clip(np.median(p[:, :2], axis=0), [.566, -.155], [.634, -.094])
    for _, target in plan[4:]:
        target[1, [0, 1, 4]] = [x, y, np.arctan2(.35-x, .30+y)]
    return plan


def lift_lip(view):
    """Use the outside of the pads to lift the hanging edge onto the table."""
    def move(dt, y, z):
        target = view["command"].copy()
        target[1] = [.601, y, z, .036, np.arctan2(-.251, .30+y)]
        return dt, target
    return [move(2.1, -.408, .18), move(1., -.408, .003),
            move(.55, -.379, .003), move(.6, -.36, .019),
            move(.85, -.295, .020), move(.8, -.295, .16)]


def align_back(view):
    """Gather the far edges with both pads just above the table."""
    def move(dt, y, z):
        target = view["command"].copy()
        target[1] = [.609, y, z, .024, np.arctan2(-.259, .30+y)]
        return dt, target
    return [move(1.65, .096, .136), move(.88, .096, .018),
            move(.91, .021, .018), move(.78, .021, .158)]


def push_left(view):
    """Move the loose end of the shorts further onto the towel."""
    plan = square_stack(view)
    for _, t in plan[-2:]:
        t[1, 0] = .481
        t[1, 4] = np.arctan2(.35-.481, .254)+np.pi/2
    return plan


def roll_lip(view):
    """Lift the exposed front edge and lay it back over the base of the pile."""
    def move(dt, y, h, gap):
        target = view["command"].copy()
        target[1] = [.586, y, h, gap, np.arctan2(-.236, .30+y)+np.pi/2]
        return dt, target
    return [move(1.8, -.338, .175, .070), move(.94, -.338, .016, .070),
            move(.7, -.338, .016, .004), move(.65, -.318, .069, .003),
            move(.85, -.249, .059, .003), move(.55, -.249, .059, .067),
            move(.7, -.249, .17, .067)]


def fold_back(view):
    """Guide the exposed far cuff toward the middle of the pile."""
    def move(dt, x, y, z):
        target = view["command"].copy()
        target[1] = [x, y, z, .024, np.arctan2(.35-x, .30+y)]
        return dt, target
    return [move(1.9, .662, .094, .135), move(.86, .662, .094, .017),
            move(.97, .656, .006, .018), move(.79, .656, .006, .162)]


def fold_side(view):
    """Sweep the outer shirt edge inward above the lower towel."""
    def move(dt, x, z):
        target = view["command"].copy()
        target[1] = [x, -.166, z, .035, np.arctan2(.35-x, .134)+np.pi/2]
        return dt, target
    return [move(1.65, .825, .146), move(.85, .825, .035),
            move(.95, .748, .037), move(.75, .748, .159)]


def nudge_edge(view, *, end=-.322):
    """Bring the exposed towel lip in without dragging across the other layers."""
    def move(dt, y, z):
        target = view["command"].copy()
        target[1] = [.566, y, z, .038, np.arctan2(-.216, .30+y)]
        return dt, target
    return [move(2., -.384, .158), move(.9, -.384, .0165),
            move(.75, end, .0165), move(.8, end, .156)]


def short_nudge(view):
    return nudge_edge(view, end=-.339)
