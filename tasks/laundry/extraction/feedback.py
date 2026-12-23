"""Sample the recorded trajectory for post-trial visual feedback."""
import numpy as np


def replay(data, output):
    import mujoco as mj
    from PIL import Image, ImageDraw
    from ..yam import station
    from ..yam_render import view

    model = station()
    pose = mj.MjData(model)
    size = (520, 310)
    sheet = Image.new("RGB", (3*size[0], 3*size[1]))
    for k, i in enumerate(np.linspace(299, len(data["time"])-1, 9).round().astype(int)):
        pose.qpos[:] = data["qpos"][i]
        mj.mj_forward(model, pose)
        frame = view(model, pose, data["xyz"][i], data["faces"], data["offsets"],
                     np.array([-.33, -.1, .1]), 423., (50, -10), size)
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, 89, 26), fill="#182a37")
        draw.text((8, 4), f'{data["time"][i]:.2f} s', fill="white", font_size=16)
        sheet.paste(frame, (size[0]*(k%3), size[1]*(k//3)))
    sheet.save(output, quality=90)
