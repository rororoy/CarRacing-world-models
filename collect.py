"""Record drives from an automatic driver, to train the world models."""
import math
from pathlib import Path

import numpy as np
import gymnasium as gym
from PIL import Image
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
SKIP = 50      # skip the first 50 frames, every game starts with garbage zoom-in that lasts exactly 50 steps
SIZE = 64      # frames are shrunk from 96x96 to 64x64


def steer_towards_track(env, look_ahead=6, k=1.5):
    """Return a steering value in [-1, 1] that turns the car toward a point ahead on the track."""
    u = env.unwrapped
    car = u.car.hull
    pos = np.array(car.position)                                       # shape (2,)
    forward = np.array([-math.sin(car.angle), math.cos(car.angle)])    # direction the car faces
    track = np.array([p[2:4] for p in u.track])                        # shape (N, 2)

    distances = ((track - pos) ** 2).sum(axis=1)
    closest_point = np.argmin(distances)

    target = track[(closest_point + look_ahead) % len(track)]
    d = (target - pos)
    cross = forward[0] * d[1] - forward[1] * d[0]
    dot = forward[0] * d[0] + forward[1] * d[1]
    target_angle = math.atan2(cross, dot)
    return np.clip(-k*target_angle, -1, 1)


def record_episode(seed, rng):
    env = gym.make("CarRacing-v3")
    obs, info = env.reset(seed=seed)
    frames, actions = [], []
    burst_left = 0          # how many random steps are left in the current burst
    t = 0
    while True:
        if burst_left > 0:
            burst_left -= 1
            action = rng.uniform([-1, 0, 0], [1, 1, 1])
        else:
            speed = np.linalg.norm(env.unwrapped.car.hull.linearVelocity) # current speed as the norm of the velocity
            steer = np.clip(steer_towards_track(env) + rng.normal(0, 0.1), -1, 1) # get the current steer + noise
            gas = 0.5 if speed < 35 else 0.0 # if to apply gas
            brake = 0.3 if abs(steer) > 0.8 and speed > 30 else 0.0 # if to break
            action = np.array([steer, gas, brake], dtype=np.float32)
            if rng.random() < 0.02: # roll the dice if to start doing random actions
                burst_left = rng.integers(5,16) # choose for how long
        if t >= SKIP:
            shrink = np.array(Image.fromarray(obs).resize((SIZE, SIZE)))  # 64x64 copy of the picture
            frames.append(shrink)  # save the picture
            actions.append(action)
        obs, reward, terminated, truncated, info = env.step(action)
        t += 1
        if terminated or truncated:
            break
    env.close()
    return np.array(frames, dtype=np.uint8), np.array(actions, dtype=np.float32)


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)       # a fixed seed makes the recordings repeatable
    for seed in range(3):                 # start with 3 games; later 300
        frames, actions = record_episode(seed, rng)
        np.savez_compressed(DATA_DIR / f"ep_{seed:03d}.npz",
                            frames=frames, actions=actions, seed=seed)
        print(f"game {seed}: frames {frames.shape}, actions {actions.shape}")

        for i, n in enumerate([0, 25, 50, 75, 100, 125]):
            plt.subplot(1, 6, i + 1);
            plt.imshow(frames[n]);
            plt.title(f"step {n}");
            plt.axis("off")
        plt.show()