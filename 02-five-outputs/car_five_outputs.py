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

start_w = [[0.2111060203314282, 0.3884988097147048, 0.7859504139432899, -0.3546758894622947, -0.254975639178198, -0.5579690818689945, -0.2805419062050671, 0.10424077156448847], [-1.3516994103743785, 0.10697151932256249, 0.7886501174043543, -0.7515422124882578, 0.5303641904065495, 0.40403631636396053, 0.5805977456013555, 1.0629166226891515], [1.1319202815958236, 0.18007408304633024, -0.04266654165496453, -0.12347720701628401, -0.7235930281522237, 0.7950648770514219, -0.29781251383025886, -0.10796419129599516], [0.7234367373683801, -0.12275475515946707, 0.5361849564116252, 0.17398146431270806, -0.3582208642080035, -0.42672933003604824, -0.2541628268086281, -0.7389102816397879], [-0.3317874451493861, 0.3289335900389492, -0.6910498687756327, -0.5112132957901776, 0.1069302208519142, 0.5060871042371891, 0.20273395497562513, -0.018738373909097994]]
start_bias = [0.1312219507203497, 1.0300517346333584, -0.15337400745324825, -0.9199068360173219, 0.6783430763685027]

for i in range(20): #setup
    w_under = []
    bias_under = []
    scores.append(0)
    for k in range(5):
        bias_under.append(start_bias[k])
        w_out = []
        for j in range(8):
            w_out.append(start_w[k][j])
        w_under.append(w_out)
    w.append(w_under)
    bias.append(bias_under)

for i in range(1,20):
    for k in range(5):
        for j in range(8):
            w[i][k][j] += learning*random.uniform(-1,1)
        bias[i][k] += learning*random.uniform(-1,1)

for run in range(100):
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
                pixels = env.step(0)[0]
            game = 0
            game_best = -1000
            stuck = 0
            while (1):
                n_90,n_45,n_20,n_0,p_20,p_45,p_90,speed = distances(pixels)
                action = 0
                best_pred = -1000000
                for k in range(5):
                    pred = n_90*w[i][k][0]+n_45*w[i][k][1]+n_20*w[i][k][2]+n_0*w[i][k][3]+p_20*w[i][k][4]+p_45*w[i][k][5]+p_90*w[i][k][6]+speed*w[i][k][7]+bias[i][k]
                    if pred > best_pred:
                        best_pred = pred
                        action = k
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
        print(f'\t{best_score}')
    for i in range(20):
        for k in range(5):
            for j in range(8):
                w[i][k][j] = w[best_index][k][j]
            bias[i][k] = bias[best_index][k]

    for i in range(1,20):
        for k in range(5):
            for j in range(8):
                w[i][k][j] += learning*random.uniform(-1,1)
            bias[i][k] += learning*random.uniform(-1,1)
    print(best_score)

env.close()