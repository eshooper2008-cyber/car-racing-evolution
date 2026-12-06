import gymnasium as gym
import math
import numpy as np

w = [[-0.5324818541721164, 0.0813642240568348, -0.5278470739795014, 0.7405417376017259, 0.6017649426442363, 0.5395172323578599, 0.8951844684138915, 0.01593245366184689, -0.010761479425523038, 0.15342095282956364, 0.13776949593951449], [0.5489177980305542, -0.33424775570053483, 0.17780979527787066, 0.37173928217783436, -0.6833662840543384, -0.1442718227278048, -1.1283521374774552, -1.0232942758856851, -0.007242299163071222, 0.31089250854818706, 0.010549520519714254], [1.0246113547329687, -1.5585082566073645, 0.5723909274370338, -0.3984071321248039, -0.3905670206464782, 0.524829509643962, -1.1631029865008629, 1.5845321406959358, -0.1478801934516345, -0.24359766807389543, -0.08328310465909419]]
bias = [-0.41360477590860256, 0.4011197802809891, -1.0187799847657002]

angles = [-1.5707, -0.7854, -0.35, 0, 0.35, 0.7854, 1.5707]
tracks = [4004, 1001, 7007]

env = gym.make("CarRacing-v3", continuous=True, render_mode="human", max_episode_steps=3000)

def inputs(pixels):
    values = []
    for a in angles:
        for i in range(84):
            x = round(48 + i*math.sin(a))
            y = round(67 - i*math.cos(a))
            if x<0 or x>95 or y<0 or y>83:
                break
            if pixels[y][x][1]>pixels[y][x][0]:
                break
        values.append(i/84)
    speedx,speedy = env.unwrapped.car.hull.linearVelocity
    values.append((speedx**2+speedy**2)**0.5/100)
    return values

for seed in tracks:
    pixels = env.reset(seed=seed)[0]
    for m in range(50):
        pixels = env.step(np.array([0,0,0]))[0]
    values = inputs(pixels)
    prev = [values[2], values[3], values[4]]
    total = 0
    while (1):
        values = inputs(pixels)
        changes = [(values[2]-prev[0])*10, (values[3]-prev[1])*10, (values[4]-prev[2])*10]
        prev = [values[2], values[3], values[4]]
        values = values + changes
        preds = []
        for k in range(3):
            pred = bias[k]
            for j in range(11):
                pred += values[j]*w[k][j]
            preds.append(pred)
        steer = max(-1,min(1,preds[0]))
        gas = max(0,min(1,preds[1]))
        brake = max(0,min(1,preds[2]))
        pixels, reward, terminated, truncated, info = env.step(np.array([steer,gas,brake]))
        total += reward
        if terminated or truncated:
            break
    print("track", seed, "score", round(total,1), "lap finished:", info.get("lap_finished", False))

env.close()
