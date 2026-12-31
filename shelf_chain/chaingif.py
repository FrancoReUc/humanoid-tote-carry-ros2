"""GIF of the whole chain: robot from behind and above on the left, plan view of the route with the running skill on the right. usage: chaingif.py CASE OUT NET"""
import sys, numpy as np, mujoco, chain as C, fshelf as S
from PIL import Image, ImageDraw, ImageFont
case, out = int(sys.argv[1]), sys.argv[2]; ims, st, n = [], {}, [0]; W, HH, PW = 600, 400, 200; EVERY = 18     # a picture each .36 s, shown .09 s: four times real speed
STEPS = ("walk up", "pick", "carry", "to the table", "put down", "let go", "step back")
try: F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
except OSError: F = ImageFont.load_default()
def film(p):
    n[0] += 1; slow = p.phase in ("pick", "put down", "let go")
    if n[0] % (EVERY // 2 if slow else EVERY): return
    m, d = p.sim.model, p.sim.data
    if not st: st.update(r=mujoco.Renderer(m, HH, W), yaw=p.yaw, look=d.qpos[:3].copy(), trail=[], shelf=p.rack[:2].copy())
    st["yaw"] += .12 * C.wrap(p.yaw - st["yaw"]); st["look"] += .3 * (d.qpos[:3] - st["look"]); st["trail"].append(d.qpos[:2].copy())
    c = mujoco.MjvCamera(); near = p.phase not in ("carry", "to the table"); st["dist"] = st.get("dist", 2.6) + .1 * ((2.5 if near else 4.2) - st.get("dist", 2.6))
    c.lookat[:] = [*st["look"][:2], .75]; c.distance = st["dist"]; c.azimuth = np.degrees(st["yaw"]) + (55 if near else 28); c.elevation = -18 if near else -26
    hide = [g for g in range(m.ngeom) if m.geom(g).name in ("shelf_upper", "shelf_post_0", "shelf_post_1", "shelf_post_2", "shelf_post_3")] if p.phase in ("pick",) else []
    old = m.geom_rgba[hide, 3].copy(); m.geom_rgba[hide, 3] = .15; st["r"].update_scene(d, c); im = st["r"].render().copy(); m.geom_rgba[hide, 3] = old
    pl = Image.new("RGB", (PW, HH), (250, 250, 250)); dr = ImageDraw.Draw(pl); way, obs = C.layout(st["x"]); k = 19.0; X = lambda a: (PW / 2 + k * (a[0] - way[-1][0]), 285 - k * (a[1] - .0) )
    def rect(c, a, b, col): u, v = X((c[0] - a, c[1] + b)), X((c[0] + a, c[1] - b)); dr.rectangle([*u, *v], fill=col)
    rect((st["x"] + .1, 0), .2, .5, (70, 95, 140)); rect((way[-1][0], way[-1][1] + .06), .5, .2, (70, 95, 140)); [rect(o, .25, .25, (150, 150, 150)) for o in obs]
    if len(st["trail"]) > 1: dr.line([X(a) for a in st["trail"]], fill=(200, 90, 40), width=2)
    b = X(p.tote()[0][:2]); dr.rectangle([b[0] - 3, b[1] - 3, b[0] + 3, b[1] + 3], fill=(215, 150, 20)); a = X(d.qpos[:2]); dr.ellipse([a[0] - 4, a[1] - 4, a[0] + 4, a[1] + 4], fill=(30, 30, 30))
    for i, w in enumerate(STEPS): on = w == p.phase; dr.text((12 + 98 * (i % 2), 322 + 19 * (i // 2)), w, fill=(20, 20, 20) if on else (175, 175, 175), font=F); on and dr.rectangle([4 + 98 * (i % 2), 325 + 19 * (i // 2), 8 + 98 * (i % 2), 335 + 19 * (i // 2)], fill=(200, 90, 40))
    ims.append(Image.fromarray(np.hstack([im, np.asarray(pl)])))
st0 = np.random.default_rng(500 + case + S.DRAW).uniform(1.2, 1.9)
class Keep(dict):
    pass
st["x"] = st0; _f = film
def film2(p):
    if "r" not in st: x = st.pop("x", st0); _n = dict(r=mujoco.Renderer(p.sim.model, HH, W), yaw=p.yaw, look=p.sim.data.qpos[:3].copy(), trail=[], x=x); st.update(_n)
    _f(p)
r = C.run(case, S.Net(sys.argv[3]), film=film2); print(case, r, len(ims))
pick_ = [ims[j] for j in np.linspace(0, len(ims) - 1, 16).astype(int)]; pal = Image.new("RGB", (3200, 1600)); [pal.paste(i, (800 * (k % 4), 400 * (k // 4))) for k, i in enumerate(pick_)]
extra = np.asarray(pal).reshape(-1, 3).astype(int); vivid = extra[(extra.max(1) - extra.min(1)) > 70]; w_ = min(len(vivid), 1280000); pal = Image.fromarray(np.r_[np.asarray(pal).reshape(-1, 3)[::4], np.resize(vivid, (400000, 3)).astype(np.uint8)][: (1720000 - 280000) // 800 * 800].reshape(-1, 800, 3)[:]) if len(vivid) else pal      # one palette for all frames, strong colours counted more
pal = pal.quantize(128); q = [i.quantize(palette=pal, dither=0) for i in ims]; q[0].save(out, save_all=True, append_images=q[1:], duration=90, loop=0, optimize=True)
k = np.linspace(3, len(ims) - 1, 12).astype(int); s = Image.new("RGB", (2400, 1600)); [s.paste(ims[j], (800 * (i % 3), 400 * (i // 3))) for i, j in enumerate(k)]; s.resize((1500, 1000)).save(out.replace(".gif", ".png"))
