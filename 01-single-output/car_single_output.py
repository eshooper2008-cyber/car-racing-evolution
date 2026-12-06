import gymnasium as gym
env = gym.make("CarRacing-v3", continuous=False)
import math
import random
#pixels [row][col][R,G,B]



# 90 > 1.5707
#45 > 0.7854
#20 >0.35
#0 > 0
pixels = env.reset()[0]
for i in range(50):
    pixels = env.step(0)[0]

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
    return n_90,n_45,n_20,n_0,p_20,p_45,p_90,speed

def close(pred):
    if pred<0:
        return 0
    elif pred>3:
        return 3
    elif pred<0.5:
        return 0
    elif pred<1.5:
        return 1
    elif pred<2.5:
        return 2
    else:
        return 3






w = []
bias = []
scores = []
learning = 0.2
best_index = 0
best = []
best_score = 0


# score close to 0,1,2,3

for i in range(20): #setup
    w_under = []
    scores.append(0)
    bias.append(random.uniform(-1,1))
    for j in range(8):
        w_under.append(random.uniform(-1,1))
    w.append(w_under)

for run in range(10):
    best_score = -1000
    best_index = 0
    for i in range(20):
        total = 0
        pixels = env.reset()[0]
        for m in range(50):
            pixels = env.step(0)[0]
        while (1):
            n_90,n_45,n_20,n_0,p_20,p_45,p_90,speed = distances(pixels)
            pred = n_90*w[i][0]+n_45*w[i][1]+n_20*w[i][2]+n_0*w[i][3]+p_20*w[i][4]+p_45*w[i][5]+p_90*w[i][6]+speed*w[i][7]+bias[i]

            pred = close(pred)
            pixels, reward, terminated, truncated, info = env.step(pred)
            total += reward
            if terminated or truncated:
                break
        scores[i] = total
        if scores[i] > best_score:
            best_score = total
            best_index = i
    for i in range(20):
        for j in range(8):
            w[i][j] = w[best_index][j]
        bias[i] = bias[best_index]


    for i in range(1,20):
        for j in range(8):
            w[i][j] += learning*random.uniform(-1,1)
        bias[i] += learning*random.uniform(-1,1)

    print(best_score)
















env.close()
