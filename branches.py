"""Experiment 2, step 1: record four REAL futures from the same moment.

For each test track, the same drive is replayed 4 times. Up to the branch point all four are
identical. From there on, each one holds a different action: left, straight, right or brake.
The result is saved in the same layout as a test segment: 5 frames to watch, 50 that follow.
"""
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

from collect import SIZE, steer_towards_track
from evaluate import CONTEXT, SEQ_LEN

# ---- settings ----
QUICK_TEST = False # True: 2 tracks, to check it works. False: all 50.
TEST_SEEDS = range(450, 500) # the 50 tracks neither model was trained on
ACTIONS = {
    "left":     [-0.5, 0.0, 0.0],
    "straight": [ 0.0, 0.0, 0.0],
    "right":    [ 0.5, 0.0, 0.0],
    "brake":    [ 0.0, 0.0, 0.8],
}
OUT_DIR = Path("runs/exp2")
BRANCH_RANGES = [(100, 350), (400, 650), (700, 900)]


def autopilot(env):
    """The automatic driver from collect.py, but with NO noise and NO random bursts.
    Returns an action [steer, gas, brake] as a float32 array of shape (3,)"""
    speed = np.linalg.norm(env.unwrapped.car.hull.linearVelocity)  # current speed as the norm of the velocity
    steer = np.clip(steer_towards_track(env), -1, 1)  # get the current steer
    gas = 0.5 if speed < 35 else 0.0  # if to apply gas
    brake = 0.3 if abs(steer) > 0.8 and speed > 30 else 0.0  # if to break
    action = np.array([steer, gas, brake], dtype=np.float32)
    return action


def drive(seed, branch_at, branch_action):
    """Replay one track and branch off.
    branch_at: the game step at which branch_action is taken for the first time.
    Returns frames (SEQ_LEN, 64, 64, 3) uint8 and actions (SEQ_LEN, 3) float32"""
    env = gym.make("CarRacing-v3")
    obs, info = env.reset(seed=seed)
    frames, actions = [], []
    start = branch_at - (CONTEXT - 1) # so the branch point is frame 4, the last watched one
    t = 0
    while len(frames) < SEQ_LEN:
        if t < start:
            action = autopilot(env)
        else:
            if t < branch_at:
                action = autopilot(env)
            else:
                action = np.array(branch_action, dtype=np.float32)
            shrink = np.array(Image.fromarray(obs).resize((SIZE, SIZE)))  # 64x64 copy of the picture
            frames.append(shrink)  # save the picture
            actions.append(action)
        obs, reward, terminated, truncated, info = env.step(action)
        t += 1
        if terminated or truncated:
            raise RuntimeError(f"game {seed} ended early at step {t}")
    env.close()
    return np.array(frames, dtype=np.uint8), np.array(actions, dtype=np.float32)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    seeds = list(TEST_SEEDS)[:2] if QUICK_TEST else list(TEST_SEEDS)

    all_frames, all_actions, all_seeds, branch_points = [], [], [], [] # one entry per scene
    for seed in seeds:
        points = [rng.integers(low, high) for low, high in BRANCH_RANGES]
        for point in points:
            branched_frames, branched_actions = [], []
            for action in ACTIONS.values():
                frames, actions = drive(seed, point, action)
                branched_frames.append(frames)
                branched_actions.append(actions)
            branched_frames = np.stack(branched_frames, axis=0) # (4, 55, 64, 64, 3)
            branched_actions = np.stack(branched_actions, axis=0) # (4, 55, 3)

            # check first replay frames are equal between all branches
            for branch in branched_frames:
                assert np.array_equal(branch[:CONTEXT], branched_frames[0][:CONTEXT]), "the watched frames differ"
            left, right = list(ACTIONS).index("left"), list(ACTIONS).index("right")
            assert not np.array_equal(branched_frames[left][-1], branched_frames[right][-1]), "left and right end the same"

            all_frames.append(branched_frames)
            all_actions.append(branched_actions)
            all_seeds.append(seed)
            branch_points.append(point)
            print(f"track {seed}, branch at step {point}")

    np.savez_compressed(OUT_DIR / "branches.npz",
                        frames=np.stack(all_frames),
                        actions=np.stack(all_actions),
                        seeds=all_seeds, branch_points=branch_points, names=list(ACTIONS))
    print(f"saved {len(all_frames)} scenes")


if __name__ == "__main__":
    main()
