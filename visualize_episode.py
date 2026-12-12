"""Показать кадры одного демо-эпизода и действия на этих шагах.

Запуск:
    python3 visualize_episode.py dataset/demo/episode_0000.npz
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Кадры демо-эпизода")
    parser.add_argument("episode", type=str, help="Путь к episode_XXXX.npz")
    parser.add_argument("--out", type=str, default="episode_frames.png")
    args = parser.parse_args()

    data = np.load(args.episode)
    obs = data["obs"]
    actions = data["actions"]
    print(f"obs: {obs.shape} {obs.dtype}")
    print(f"actions: {actions.shape} {actions.dtype}")

    steps = [0, 10, 20, 30]
    fig, axes = plt.subplots(1, len(steps), figsize=(12, 3))
    for ax, step in zip(axes, steps):
        if step >= len(obs):
            ax.set_title(f"step {step}: нет кадра")
            ax.axis("off")
            continue
        ax.imshow(obs[step])
        ax.set_title(f"step {step}")
        ax.axis("off")
        vector = np.array2string(actions[step], precision=3, separator=", ")
        print(f"action[{step}] = {vector}")
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"Сохранено: {args.out}")


if __name__ == "__main__":
    main()
