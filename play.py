"""Play CarRacing yourself with the arrow keys.

Controls:  left/right = steer,  up = gas,  down = brake,
           R = new track,  Esc or closing the window = quit.

This is also the smallest example of how every Gymnasium environment works:
    obs, info = env.reset(seed=...)          # start a game, get the first frame
    obs, reward, terminated, truncated, info = env.step(action)   # one step
The world models in this project learn exactly this step: (frames, action) -> next frame.
"""
import numpy as np
import pygame
import gymnasium as gym

env = gym.make("CarRacing-v3", render_mode="human")   # "human" opens a window
action = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # [steering -1..1, gas 0..1, brake 0..1]

seed = 0          # the same seed always gives the same track
running = True
while running:
    obs, info = env.reset(seed=seed)   # obs is a 96x96x3 image of the screen
    total_reward, steps = 0.0, 0
    restart = False
    while running and not restart:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE: running = False
                if event.key == pygame.K_r:      restart = True
        keys = pygame.key.get_pressed()
        action[0] = -1.0 if keys[pygame.K_LEFT] else (1.0 if keys[pygame.K_RIGHT] else 0.0)
        action[1] = 1.0 if keys[pygame.K_UP] else 0.0
        action[2] = 0.8 if keys[pygame.K_DOWN] else 0.0

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if terminated or truncated:   # finished the lap, drove too far off, or ran out of time
            break
    print(f"track {seed}: {steps} steps, score {total_reward:.0f}")
    seed += 1     # next game gets a new track
env.close()
