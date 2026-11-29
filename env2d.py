"""Tiny batched 2D pixel env for world-model experiments. Only needs numpy.

World (coordinates in [0, 1], y grows downward):
  white square = agent    moved by your actions
  green square = goal     +1 reward on touch, then respawns somewhere random
  red ball     = hazard   bounces around on its own, -1 reward per step touched

Actions: 0 noop, 1 up, 2 down, 3 left, 4 right
Obs:     uint8 images, shape (n, size, size, 3)
Episodes always last exactly `max_steps` steps, for every env in the batch.

    env = Env(n=16)
    obs = env.reset()
    obs, reward, done = env.step(env.sample_actions())

    data = collect(n=256, steps=64)   # offline dataset from a random policy
    data["obs"]     # (256, 65, 64, 64, 3) uint8   obs[:, t+1] follows action[:, t]
    data["action"]  # (256, 64) int64
    data["reward"]  # (256, 64) float32

    save_png("eps.png", data["obs"][:4, :16])   # still frames in a grid
    save_html("eps.html", data["obs"][:8])      # animation, open in a browser

Saved files go into the out/ folder next to this file (absolute paths are kept as is).
Run `python env2d.py` to write out/env2d_sample.png and out/env2d_sample.html.
"""
import base64
import os
import struct
import zlib

import numpy as np

N_ACTIONS = 5
MOVES = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]], dtype=np.float32)  # (dx, dy)

AGENT_SPEED = 0.05
HAZARD_SPEED = 0.03
R = 0.06  # half-size of every object

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

BG, AGENT, GOAL, HAZARD = (20, 20, 30), (240, 240, 240), (60, 220, 90), (230, 60, 60)


class Env:
    def __init__(self, n=1, size=64, max_steps=64, seed=0):
        self.n, self.size, self.max_steps = n, size, max_steps
        self.rng = np.random.default_rng(seed)
        self._px = (np.arange(size, dtype=np.float32) + 0.5) / size  # pixel centres
        self.reset()

    def reset(self):
        n = self.n
        self.t = 0
        self.agent = self._rand_pos(n)
        self.goal = self._rand_pos(n)
        self.hazard = self._rand_pos(n)
        angle = self.rng.uniform(0, 2 * np.pi, n)
        self.hazard_vel = (HAZARD_SPEED * np.stack([np.cos(angle), np.sin(angle)], 1)).astype(np.float32)
        return self.render()

    def step(self, action):
        """action: int or int array (n,). Returns obs (n,H,W,3), reward (n,), done (bool)."""
        action = np.broadcast_to(np.asarray(action, dtype=np.int64), (self.n,))
        self.agent = np.clip(self.agent + AGENT_SPEED * MOVES[action], R, 1 - R)

        # hazard moves in a straight line and bounces off the walls
        self.hazard = self.hazard + self.hazard_vel
        out = (self.hazard < R) | (self.hazard > 1 - R)
        self.hazard_vel = np.where(out, -self.hazard_vel, self.hazard_vel)
        self.hazard = np.clip(self.hazard, R, 1 - R)

        got_goal = self._touching(self.agent, self.goal)
        hit = self._touching(self.agent, self.hazard)
        reward = got_goal.astype(np.float32) - hit.astype(np.float32)
        self.goal = np.where(got_goal[:, None], self._rand_pos(self.n), self.goal)

        self.t += 1
        return self.render(), reward, self.t >= self.max_steps

    def render(self):
        img = np.empty((self.n, self.size, self.size, 3), dtype=np.uint8)
        img[:] = BG
        img[self._square(self.goal)] = GOAL
        img[self._circle(self.hazard)] = HAZARD
        img[self._square(self.agent)] = AGENT
        return img

    def sample_actions(self):
        return self.rng.integers(0, N_ACTIONS, self.n)

    @property
    def state(self):
        """Ground-truth low-dim state (n, 8): agent xy, goal xy, hazard xy, hazard vel xy."""
        return np.concatenate([self.agent, self.goal, self.hazard, self.hazard_vel], 1)

    def _rand_pos(self, n):
        return self.rng.uniform(R, 1 - R, (n, 2)).astype(np.float32)

    @staticmethod
    def _touching(a, b):
        return np.abs(a - b).max(1) < 2 * R

    def _square(self, pos):  # -> bool mask (n, H, W)
        in_x = np.abs(self._px[None, :] - pos[:, 0:1]) < R
        in_y = np.abs(self._px[None, :] - pos[:, 1:2]) < R
        return in_y[:, :, None] & in_x[:, None, :]

    def _circle(self, pos):
        dx = self._px[None, None, :] - pos[:, 0, None, None]
        dy = self._px[None, :, None] - pos[:, 1, None, None]
        return dx**2 + dy**2 < R**2


def collect(n=256, steps=64, size=64, seed=0, repeat=0.8):
    """Roll out `n` episodes of a random policy that repeats its previous action
    with probability `repeat` (so the agent actually travels instead of jittering)."""
    env = Env(n=n, size=size, max_steps=steps, seed=seed)
    obs = np.empty((n, steps + 1, size, size, 3), dtype=np.uint8)
    action = np.empty((n, steps), dtype=np.int64)
    reward = np.empty((n, steps), dtype=np.float32)
    obs[:, 0] = env.reset()
    a = env.sample_actions()
    for t in range(steps):
        a = np.where(env.rng.random(n) < repeat, a, env.sample_actions())
        action[:, t] = a
        obs[:, t + 1], reward[:, t], _ = env.step(a)
    return {"obs": obs, "action": action, "reward": reward}


def save_png(path, frames, pad=1):
    """Save frames as one image. frames: (H,W,3), (T,H,W,3) -> a row,
    or (B,T,H,W,3) -> a grid with one row per sequence. Handy for model-vs-truth."""
    frames = np.asarray(frames, dtype=np.uint8)
    while frames.ndim < 5:
        frames = frames[None]
    b, t, h, w, _ = frames.shape
    path = _out_path(path)
    with open(path, "wb") as f:
        f.write(_png_bytes(_sheet(frames, pad)))
    return path


def save_html(path, frames, fps=10, scale=3):
    """Save frames (T,H,W,3) or (B,T,H,W,3) as an animation you open in a browser.
    Every sequence plays side by side, looping. Space pauses, left/right step."""
    frames = np.asarray(frames, dtype=np.uint8)
    while frames.ndim < 5:
        frames = frames[None]
    b, t, h, w, _ = frames.shape
    sheet = base64.b64encode(_png_bytes(_sheet(frames, 0))).decode()
    path = _out_path(path)
    with open(path, "w") as f:
        f.write(f"""<!doctype html><meta charset="utf-8"><title>{os.path.basename(path)}</title>
<body style="background:#111;color:#ccc;font:14px monospace">
<div id="info"></div><div id="grid" style="display:flex;flex-wrap:wrap;gap:6px;margin-top:8px"></div>
<script>
const B={b},T={t},H={h},W={w},S={scale},FPS={fps};
const img=new Image(); img.src="data:image/png;base64,{sheet}";
const ctxs=[]; for(let i=0;i<B;i++){{const c=document.createElement("canvas");
  c.width=W*S;c.height=H*S;grid.appendChild(c);const x=c.getContext("2d");
  x.imageSmoothingEnabled=false;ctxs.push(x);}}
let t=0,playing=true;
function draw(){{ctxs.forEach((x,i)=>x.drawImage(img,t*W,i*H,W,H,0,0,W*S,H*S));
  info.textContent=`t = ${{t}} / ${{T-1}}   (space: pause, arrows: step)`;}}
img.onload=()=>{{draw();setInterval(()=>{{if(playing){{t=(t+1)%T;draw();}}}},1000/FPS);}};
onkeydown=e=>{{if(e.key==" "){{playing=!playing;e.preventDefault();}}
  if(e.key=="ArrowRight"){{playing=false;t=(t+1)%T;draw();}}
  if(e.key=="ArrowLeft"){{playing=false;t=(t+T-1)%T;draw();}}}};
</script>""")
    return path


def _out_path(path):  # relative paths land in OUT_DIR, never in the project root
    path = os.path.join(OUT_DIR, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _sheet(frames, pad):  # (B,T,H,W,3) -> one image, rows = sequences, columns = time
    b, t, h, w, _ = frames.shape
    frames = np.pad(frames, ((0, 0), (0, 0), (0, pad), (0, pad), (0, 0)), constant_values=90)
    return frames.transpose(0, 2, 1, 3, 4).reshape(b * (h + pad), t * (w + pad), 3)


def _png_bytes(img):
    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"".join(b"\x00" + row.tobytes() for row in img)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", img.shape[1], img.shape[0], 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    data = collect(n=8, steps=64)
    for k, v in data.items():
        print(f"{k:7s} {v.shape} {v.dtype}")
    print("wrote", save_png("env2d_sample.png", data["obs"][:4, :16]), "(4 episodes, first 16 frames)")
    print("wrote", save_html("env2d_sample.html", data["obs"]), "(8 episodes animated, open in a browser)")
