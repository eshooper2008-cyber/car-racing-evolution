import gymnasium as gym
env = gym.make("CarRacing-v3", continuous=True, max_episode_steps=2000)
import math
import random
import numpy as np
#pixels [row][col][R,G,B]



# 90 > 1.5707
#45 > 0.7854
#20 >0.35
#0 > 0
pixels = env.reset()[0]
for i in range(50):
    pixels = env.step(np.array([0,0,0]))[0]

def distances(pixels):

    x0 = 48
    y0 = 67
    x = 0
    y = 0
    for i in range(84):
        x = round(x0 + i*math.sin(-1.5707))
        y = round(y0 - i*math.cos(-1.5707))
        if x<0 or x>95 or y<0 or y>83:
            break
        if pixels[y][x][1]>pixels[y][x][0]:
            break
    n_90 = i

    for i in range(84):
        x = round(x0 + i*math.sin(-0.7854))
        y = round(y0 - i*math.cos(-0.7854))
        if x<0 or x>95 or y<0 or y>83:
            break
        if pixels[y][x][1]>pixels[y][x][0]:
            break
    n_45 = i

    for i in range(84):
        x = round(x0 + i*math.sin(-0.35))
        y = round(y0 - i*math.cos(-0.35))
        if x<0 or x>95 or y<0 or y>83:
            break
        if pixels[y][x][1]>pixels[y][x][0]:
            break
    n_20 = i

    for i in range(84):
        x = round(x0 + i*math.sin(0))
        y = round(y0 - i*math.cos(0))
        if x<0 or x>95 or y<0 or y>83:
            break
        if pixels[y][x][1]>pixels[y][x][0]:
            break
    n_0 = i

    for i in range(84):
        x = round(x0 + i*math.sin(0.35))
        y = round(y0 - i*math.cos(0.35))
        if x<0 or x>95 or y<0 or y>83:
            break
        if pixels[y][x][1]>pixels[y][x][0]:
            break
    p_20 = i

    for i in range(84):
        x = round(x0 + i*math.sin(0.7854))
        y = round(y0 - i*math.cos(0.7854))
        if x<0 or x>95 or y<0 or y>83:
            break
        if pixels[y][x][1]>pixels[y][x][0]:
            break
    p_45 = i

    for i in range(84):
        x = round(x0 + i*math.sin(1.5707))
        y = round(y0 - i*math.cos(1.5707))
        if x<0 or x>95 or y<0 or y>83:
            break
        if pixels[y][x][1]>pixels[y][x][0]:
            break
    p_90 = i
    speedx,speedy = env.unwrapped.car.hull.linearVelocity
    speed = (speedx**2+speedy**2)**0.5
    return n_90/84,n_45/84,n_20/84,n_0/84,p_20/84,p_45/84,p_90/84,speed/100






w = []
bias = []
scores = []
learning = 0.2
best_index = 0
best = []
best_score = 0


for i in range(20): #setup
    w_under = []
    bias_under = []
    scores.append(0)
    for k in range(3):
        bias_under.append(random.uniform(-1,1))
        w_out = []
        for j in range(8):
            w_out.append(random.uniform(-1,1))
        w_under.append(w_out)
    w.append(w_under)
    bias.append(bias_under)

for run in range(10):
    best_score = -1000
    best_index = 0
    seeds = []
    for s in range(3):
        seeds.append(random.randint(0,100000))
    for i in range(20):
        total = 0
        for s in range(3):
            pixels = env.reset(seed=seeds[s])[0]
            for m in range(50):
                pixels = env.step(np.array([0,0,0]))[0]
            game = 0
            game_best = -1000
            stuck = 0
            while (1):
                n_90,n_45,n_20,n_0,p_20,p_45,p_90,speed = distances(pixels)
                preds = []
                for k in range(3):
                    pred = n_90*w[i][k][0]+n_45*w[i][k][1]+n_20*w[i][k][2]+n_0*w[i][k][3]+p_20*w[i][k][4]+p_45*w[i][k][5]+p_90*w[i][k][6]+speed*w[i][k][7]+bias[i][k]
                    preds.append(pred)
                steer = max(-1,min(1,preds[0]))
                gas = max(0,min(1,preds[1]))
                brake = max(0,min(1,preds[2]))
                action = np.array([steer,gas,brake])
                pixels, reward, terminated, truncated, info = env.step(action)
                game += reward
                if game > game_best:
                    game_best = game
                    stuck = 0
                else:
                    stuck += 1
                if terminated or truncated or stuck > 100:
                    break
            total += game
        scores[i] = total/3
        if scores[i] > best_score:
            best_score = scores[i]
            best_index = i
    for i in range(20):
        for k in range(3):
            for j in range(8):
                w[i][k][j] = w[best_index][k][j]
            bias[i][k] = bias[best_index][k]


    for i in range(1,20):
        for k in range(3):
            for j in range(8):
                w[i][k][j] += learning*random.uniform(-1,1)
            bias[i][k] += learning*random.uniform(-1,1)

    print(best_score)
    print(w[0])
    print(bias[0])
















env.close()
