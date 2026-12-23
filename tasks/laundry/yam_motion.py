"""Position servo for two dynamic YAMs with the source MJCF actuator bounds."""
import mujoco as mj
import numpy as np

from .yam import station, downward, PICK, PARK, BASES


def gauge(spec):
    # 50 g freely moving calibration piece, 3 mm off the nominal pinch centre.
    axis = np.array([-.15, -.27, 0.])
    axis /= np.linalg.norm(axis)
    angle = np.arctan2(axis[1], axis[0])
    box = spec.worldbody.add_body(name="gauge", pos=np.array(PICK)+.003*axis,
                                  quat=[np.cos(angle/2), 0., 0., np.sin(angle/2)])
    box.add_freejoint()
    box.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[.015, .022, .03], mass=.05)


def interpolate(keys, dt):
    """Yield smooth Cartesian commands (x, y, z, gap, yaw) for both hands."""
    for (t0, a), (t1, b) in zip(keys, keys[1:]):
        start, end = round(t0/dt), round(t1/dt)
        for k in range(start+1, end+1):
            u = (k-start)/(end-start)
            w = u**3*(10+u*(-15+6*u))
            yield np.asarray(a) + w*(np.asarray(b)-np.asarray(a))


class Arms:
    def __init__(self, model, start):
        self.m = model
        self.d = mj.MjData(model)
        self.dt = model.opt.timestep
        self.q = self.targets(start)
        self.d.qpos[:16] = self.q.ravel()
        mj.mj_forward(model, self.d)
        self.idx = np.r_[0:6, 8:14]
        self.motor = np.r_[0:6, 7:13]
        self.kp = model.actuator_gainprm[self.motor, 0]
        self.kd = -model.actuator_biasprm[self.motor, 2]

    def targets(self, command):
        return np.stack([downward(self.m, side, row[:3], *row[3:])
                         for side, row in zip(BASES, command, strict=True)])

    def step(self, command):
        m, d = self.m, self.d
        target = self.targets(command)
        pos = target[:, :6].ravel()
        vel = (pos-self.q[:, :6].ravel())/self.dt
        error = pos-d.qpos[self.idx]
        # Compensate residual gravity (including camera) and servo damping.
        feed = d.qfrc_bias[self.idx]-d.qfrc_gravcomp[self.idx]
        d.ctrl[self.motor] = pos + (feed + self.kd*vel)/self.kp + 2*error
        d.ctrl[[6, 13]] = target[:, 6]
        np.clip(d.ctrl, *m.actuator_ctrlrange.T, out=d.ctrl)
        mj.mj_step(m, d)
        self.q = target
        if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
            raise FloatingPointError(f"YAM integration failed at {d.time}")
        mj.mj_forward(m, d)


def bench(close=True):
    model = station(payload=gauge)
    assert model.body("gauge").jntadr[0] == 16
    def frame(t, z, opening):
        return t, [[*PICK[:2], z, opening, 0.], [*PARK, .095, 0.]]
    gap = .022 if close else .095
    keys = [frame(0, .18, .095), frame(1., .04, .095), frame(1.8, .04, gap),
            frame(2., .04, gap), frame(3.4, .24, gap), frame(4., .24, gap),
            frame(5.4, .04, gap), frame(6., .04, .095), frame(7., .18, .095)]
    arms = Arms(model, keys[0][1])
    d = arms.d
    trace = []
    for cmd in interpolate(keys, arms.dt):
        arms.step(cmd)
        error = max(np.linalg.norm(d.site(s+"grasp_site").xpos-c[:3])
                    for s, c in zip(BASES, cmd))
        trace.append([d.time, error, d.body("gauge").xpos[2], d.qpos[6:8].sum(),
                      np.max(abs(d.qvel[arms.idx])), np.max(abs(d.actuator_force[arms.motor])),
                      d.actuator_force[6]])
    return np.asarray(trace)


if __name__ == "__main__":
    for close in (True, False):
        trace = bench(close)
        print("t, error, gauge z, gap, speed, torque, drive")
        print(np.round(trace[249::250], 5))
        print("max", abs(trace).max(axis=0))
