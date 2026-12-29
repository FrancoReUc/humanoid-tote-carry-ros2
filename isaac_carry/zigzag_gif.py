"""Zigzag runs from Isaac Lab, replayed in MuJoCo: SONIC alone on top, with the correction below.

usage: zigzag_gif.py RUN_DIR OUT.gif    (RUN_DIR: the OUT folder of a run of layouts A, B and C)
"""
import json, sys
from pathlib import Path
import mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont
import zigzag_mirror as cm
import zigzag_layouts
import route_demo as rd

font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
run, out = Path(sys.argv[1]), sys.argv[2]
results = json.load(open(run / "result.json"))
scenes = []
for i, r in enumerate(results):
    mass, name, net = r["case"]
    rd.BOXES, rd.PALLET, rd.AGVS = zigzag_layouts.layout(name)
    rd.SCENE = cm.ROOT / "assets" / f"_render_{i}.xml"
    rd.write_scene(True)
    spec = mujoco.MjSpec.from_file(str(rd.SCENE))
    cm.edit(spec, float(mass), (0.0, 0.0))
    model = spec.compile()
    rd.SCENE.unlink()
    frames = np.load(run / f"case{i}.npz")["frames"]
    scenes.append((mass, name, net, r, model, mujoco.MjData(model), mujoco.Renderer(model, 320, 360), frames))
camera = mujoco.MjvCamera()
camera.distance, camera.elevation, camera.azimuth = 5.5, -52, 90
longest = max(len(s[-1]) for s in scenes)
images = []
for k in list(range(0, longest, max(1, longest // 160))) + [longest - 1] * 12:
    canvas = Image.new("RGB", (1080, 732), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), "Top: SONIC alone     Bottom: SONIC + correction     (physics in Isaac Lab)", fill=(20, 20, 20), font=font)
    for mass, name, net, r, model, data, renderer, frames in scenes:
        j = min(k, len(frames) - 1)
        data.qpos[:] = frames[j]
        mujoco.mj_forward(model, data)
        camera.lookat[:] = (frames[j][0], frames[j][1], 0.5)
        renderer.update_scene(data, camera)
        x, y = 360 * "ABC".index(name), 28 + 352 * int(net)
        canvas.paste(Image.fromarray(renderer.render()), (x, y + 32))
        end, color = "", (20, 20, 20)
        if j == len(frames) - 1 and k >= j:
            end, color = ("  GOAL", (0, 110, 80)) if r["end"] == "goal" else ("  TOTE LOST", (200, 90, 0))
        draw.text((x + 8, y + 7), f"{mass:g} kg - layout {name}{end}", fill=color, font=font)
    images.append(canvas.convert("P", palette=Image.ADAPTIVE, colors=96))
size = (images[0].width * 2 // 3, images[0].height * 2 // 3)
images = [im.convert("RGB").resize(size, Image.LANCZOS) for im in images]
palette = images[len(images) // 3].quantize(colors=96)
images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
images[0].save(out, save_all=True, append_images=images[1:], duration=110, loop=0, optimize=True)
