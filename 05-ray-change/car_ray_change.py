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
plain_scores = []
learning = 0.05
c = 0.15
best_index = 0
best = []
best_score = 0
test_seeds = [1001,2002,3003,4004,5005,6006,7007,8008,9009,10010]

start_w = [[-0.5760012997916741, 0.1302472891110517, -0.6260783470868212, 0.6108689080131725, 0.5128940608985362, 0.6152908148556906, 0.8735624589740031, 0.08987211355959618, 0.003924210831692648, -0.006248216966435384, 0.05525970437921861], [0.5955564363295567, -0.3511529270342156, 0.0037374296159630137, 0.35959935248125646, -0.7186570874859257, -0.2053200282451404, -1.152510150024659, -0.9857228741826755, 0.1614709285843106, 0.1119739463556602, 0.02594959808441387], [0.7155809664178907, -1.281932297056617, 0.5370885662735707, -0.6073391318271554, -0.5080939890869443, 0.4712960190444918, -1.0793485509552774, 1.559444155614541, -0.11217841164335986, -0.0913529505297163, -0.052678175798415564]]
start_bias = [-0.47220344115775315, 0.5125187762966336, -1.1550753435147374]

def play(i, seed):
    pixels = env.reset(seed=seed)[0]
    for m in range(50):
        pixels = env.step(np.array([0,0,0]))[0]
    n_90,n_45,n_20,n_0,p_20,p_45,p_90,speed = distances(pixels)
    prev_n_20 = n_20
    prev_n_0 = n_0
    prev_p_20 = p_20
    game = 0
    game_best = -1000
    stuck = 0
    frames = 0
    while (1):
        n_90,n_45,n_20,n_0,p_20,p_45,p_90,speed = distances(pixels)
        d_n_20 = (n_20-prev_n_20)*10
        d_n_0 = (n_0-prev_n_0)*10
        d_p_20 = (p_20-prev_p_20)*10
        prev_n_20 = n_20
        prev_n_0 = n_0
        prev_p_20 = p_20
        preds = []
        for k in range(3):
            pred = n_90*w[i][k][0]+n_45*w[i][k][1]+n_20*w[i][k][2]+n_0*w[i][k][3]+p_20*w[i][k][4]+p_45*w[i][k][5]+p_90*w[i][k][6]+speed*w[i][k][7]+d_n_20*w[i][k][8]+d_n_0*w[i][k][9]+d_p_20*w[i][k][10]+bias[i][k]
            preds.append(pred)
        steer = max(-1,min(1,preds[0]))
        gas = max(0,min(1,preds[1]))
        brake = max(0,min(1,preds[2]))
        action = np.array([steer,gas,brake])
        pixels, reward, terminated, truncated, info = env.step(action)
        game += reward
        frames += 1
        if game > game_best:
            game_best = game
            stuck = 0
        else:
            stuck += 1
        if terminated or truncated or stuck > 100:
            break
    return game, frames

def test():
    total = 0
    for seed in test_seeds:
        game, frames = play(0, seed)
        total += game
    return total/len(test_seeds)

for i in range(20): #setup
    w_under = []
    bias_under = []
    scores.append(0)
    plain_scores.append(0)
    for k in range(3):
        bias_under.append(start_bias[k])
        w_out = []
        for j in range(11):
            w_out.append(start_w[k][j])
        w_under.append(w_out)
    w.append(w_under)
    bias.append(bias_under)

print("test score at start", test())

for i in range(1,20):
    for k in range(3):
        for j in range(11):
            w[i][k][j] += learning*random.uniform(-1,1)
        bias[i][k] += learning*random.uniform(-1,1)

for run in range(30):
    best_score = -1000
    best_index = 0
    seeds = []
    for s in range(5):
        seeds.append(random.randint(0,100000))
    for i in range(20):
        total = 0
        plain = 0
        for s in range(5):
            game, frames = play(i, seeds[s])
            total += game - c*frames
            plain += game
        scores[i] = total/5
        plain_scores[i] = plain/5
        print(i, scores[i], plain_scores[i])
        if scores[i] > best_score:
            best_score = scores[i]
            best_index = i
    for i in range(20):
        for k in range(3):
            for j in range(11):
                w[i][k][j] = w[best_index][k][j]
            bias[i][k] = bias[best_index][k]

    for i in range(1,20):
        for k in range(3):
            for j in range(11):
                w[i][k][j] += learning*random.uniform(-1,1)
            bias[i][k] += learning*random.uniform(-1,1)

    print(best_score, plain_scores[best_index])
    print(w[0])
    print(bias[0])
    if run%5 == 4:
        print("test score", test())

env.close()
