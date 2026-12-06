# Car Racing with Evolution

A tiny neural network learns to drive [Gymnasium's CarRacing-v3](https://gymnasium.farama.org/environments/box2d/car_racing/) using only what it can see in the game's 96×96 camera image. It isn't trained with backpropagation. Instead, an **evolution strategy** copies the best driver, makes random changes to it, and keeps whichever copy drives best.

<p align="center">
  <img src="media/5_final.gif" width="480"><br>
  <em>The final driver on track 4004, which it never trained on: one lap in 18.5 s, score <b>900.3</b> (shown at 2× speed). Full-speed video: <a href="media/5_final.mp4">5_final.mp4</a></em>
</p>

**Final result:** a network with **36 numbers** (no hidden layer) that:
- finished **10 out of 10** laps on fixed test tracks it never trained on, averaging **875.7**
- scored **900.3** on its best track, which is the benchmark's "solved" level
- taught itself to **brake before corners**, using inputs that track how fast the road ahead is closing in

This is the third project in my from-scratch machine learning series, after [digits-neural-net](https://github.com/eshooper2008-cyber/digits-neural-net) (backpropagation) and [cartpole-evolution](https://github.com/eshooper2008-cyber/cartpole-evolution) (the same evolution strategy on a simpler game).

---

## From untrained to 900

Every clip below is the **same track (seed 4004)**, so the drivers can be compared directly. The GIFs play at 2× speed, and the bar at the top shows speed, time and score (it turns red with **BRAKE** when the car brakes).

| Untrained | Discrete, early training | Discrete, fully trained |
|---|---|---|
| <img src="media/0_untrained.gif" width="260"> | <img src="media/1_discrete_early.gif" width="260"> | <img src="media/2_discrete_trained.gif" width="260"> |
| Random weights: floors it and flies off the road. **41** | Learned to follow the road, slowly. **807**, 37.2 s | Takes corners properly. **866**, 25.4 s |

| Continuous control | Speed-shaped fitness | **Final: ray-change inputs** |
|---|---|---|
| <img src="media/3_continuous.gif" width="260"> | <img src="media/4_speed_shaped.gif" width="260"> | <img src="media/5_final.gif" width="260"> |
| Same skill, learned in 6 generations. **861**, 26.4 s | Faster cruise speed. **878**, 23.0 s | Brakes for corners. **900.3**, 18.5 s |

| Stage | Score on track 4004 | Lap time | Avg speed | Top speed | Frames braking |
|---|---|---|---|---|---|
| 0. Untrained | 41.1 | crashed | 27.8 | 66.4 | 54 |
| 1. Discrete, early | 807.2 | 37.2 s | 27.5 | 29.2 | 0 |
| 2. Discrete, trained | 866.1 | 25.4 s | 39.7 | 44.6 | 0 |
| 3. Continuous | 860.8 | 26.4 s | 36.9 | 42.4 | 0 |
| 4. Speed-shaped | 878.2 | 23.0 s | 43.2 | 50.2 | 0 |
| **5. Final** | **900.3** | **18.5 s** | **53.1** | **59.8** | **15** |

Full-speed MP4s of every stage are in [`media/`](media).

---

## The game

CarRacing-v3 is a top-down racing game from the Gymnasium library, using the Box2D physics engine. Every game generates a **new random track**, so a driver can't memorize one layout. It has to actually learn to drive.

- **What the agent sees:** a 96×96 RGB image. The camera turns with the car, so "forward" is always straight up the image.
- **Score:** each of the $N$ track tiles pays $\frac{1000}{N}$ the first time the car touches it, and every frame costs $0.1$. A full lap is therefore worth

$$\text{score} = 1000 - 0.1 \times \text{frames}$$

  so faster laps score higher. A score of **900** (a lap in about 20 seconds) is the official "solved" level.

---

## Ray sensors: turning 27,648 pixels into 8 numbers

Feeding the raw image ($96 \times 96 \times 3 = 27{,}648$ numbers) into an evolved network would need far too many weights. So the car "looks" along **7 rays** instead, and each ray measures how far the road goes before the grass starts.

- The car always sits at pixel column 48, row 67, pointing straight up.
- Rays go out at $-90^\circ, -45^\circ, -20^\circ, 0^\circ, 20^\circ, 45^\circ, 90^\circ$ (negative is left).
- For a ray at angle $\theta$, step $d = 1, 2, 3, \dots$ and check the pixel at

$$x = 48 + d\sin\theta, \qquad y = 67 - d\cos\theta$$

  (minus, because row numbers increase going down).
- A pixel counts as **grass** when its green value is bigger than its red value. Road is grey (R = G = B), the car is red, and curbs are red and white, so only grass passes. The ray stops at grass, at the image edge, or at row 84, where the dashboard starts.
- The 8th input is the car's **speed**.

**Some details I ran into:**
- Pixels are read as `pixels[row][column]`, so it's `pixels[y][x]`, the reverse of the usual $(x, y)$.
- A negative index doesn't crash in Python: `pixels[y][-3]` silently reads the **opposite** edge of the image, so the ray needs an explicit edge check.
- The first ~50 frames of every game are a zoom-in animation, so each game skips them before the network starts driving.

---

## The network and the evolution strategy

**Network:** one layer, no hidden layer. Each output is a weighted sum of the inputs plus a bias:

$$\text{output}_k = \sum_j w_{kj}\, x_j + b_k$$

**Evolution, a (1+λ) evolution strategy:**
1. Start with 20 networks.
2. Each one drives the **same set of random tracks** (a new set every generation), and its fitness is its average score.
3. The best network is copied into all 20 slots. Network 0 is kept **unchanged** (the parent), and networks 1–19 each get every weight nudged by a random amount in $\pm$ `learning`.
4. Repeat.

Because the parent always survives, a generation can't lose the best driver. It can only find a better one.

**Two tricks that kept it fair and fast:**
- **The same tracks for every network in a generation** (`env.reset(seed=...)`). Without this, a weak driver that happened to get an easy track would win.
- **Ending hopeless games early:** if the score hasn't gone up in 100 frames, the car is stuck on the grass, so the game stops. This made early generations several times faster.

---

## How I got here

### Stage 1: one output squeezed into four actions ([`01-single-output`](01-single-output/car_single_output.py))
My first version used the game's **discrete** controls (coast, right, left, gas, brake) and a **single** output neuron, rounded into an action. It barely learned. One number on a line can't represent four unrelated actions: to switch from "left" to "gas", the output has to pass through "right" on the way.

### Stage 2: one output per action ([`02-five-outputs`](02-five-outputs/car_five_outputs.py))
Five output neurons, one per action, with the **biggest one winning**. This also brought in the same-seed tracks, averaging over 3 tracks and the early ending. It learned to drive: the training score climbed from −10 to about 650, and on full-length test laps it scored about **850**. It never finished a lap during training, though, because the 1000-step time limit ran out first.

**What it learned was cruise control.** On straights it coasted 81% of the time and held itself at about 40 speed. The weight on speed in its gas output was strongly negative, so the faster it went, the less it wanted gas: a feedback loop, much like my [CartPole](https://github.com/eshooper2008-cyber/cartpole-evolution) neuron turned out to be a PD controller. That made sense, because its view only reaches about 67 pixels ahead. It **can't tell a long straight from a short one**, so a speed it could always handle was the safe choice.

### Stage 3: continuous control ([`03-continuous`](03-continuous/car_continuous.py))
Discrete mode has two hidden limits: **gas is only 20% throttle**, and you **can't steer and accelerate in the same frame**. In continuous mode the network has **3 outputs** (steering, gas, brake), each clipped to its range, with the inputs scaled to about 0–1. Starting from random weights, it went

$$42 \rightarrow 150 \rightarrow 345 \rightarrow 499 \rightarrow 836 \rightarrow 856$$

in **6 generations**, far faster than discrete mode, because a small mutation now means "a bit more steering" instead of a jump between actions. But it rediscovered the same cruise control: average gas 0.02, top speed about 42, brake never used.

### Stage 4: making speed pay ([`04-speed-shaping`](04-speed-shaping/car_speed.py))
A lap 5 seconds faster only earns 25 extra points, so evolution had no reason to take risks. I added an extra time cost **to the fitness only** (reward shaping):

$$\text{fitness} = \text{score} - c \times \text{frames}$$

- **With $c = 0.3$ on 3 tracks**, it got fast (about 21 s laps) but **brittle**: it crashed on half of the unseen tracks. It had won by being lucky with 3 easy tracks.
- **With $c = 0.15$ on 5 tracks**, it was nearly as fast and much more reliable. The training score levelled off at about **870–880**.

**The winner's curse:** that 870–880 was the best of 20 networks on 5 random tracks, which always flatters the winner. On 6 fixed test tracks, the same driver really averaged about **734**, because it got lost on one track. From then on I measured progress with a **fixed test set of 10 tracks**.

### Stage 5: ray-change inputs, where braking appears ([`05-ray-change`](05-ray-change/car_ray_change.py))
A network that only sees the current frame can't tell **how fast a corner is approaching**, so it can't judge when to brake. I added 3 inputs: how much the $-20^\circ$, $0^\circ$ and $+20^\circ$ rays changed since the last frame,

$$\Delta r = 10 \times (r_\text{now} - r_\text{previous})$$

(the ×10 is because rays only change by about 0.01 per frame). The new weights started at **0**, so training began from the stage 4 driver exactly, and evolution decided whether to use them.

It did. In the final driver's brake output, the weight on $\Delta$forward is $-0.24$ and on $\Delta$left $-0.15$. When the road ahead is **shrinking**, a negative $\Delta$ times a negative weight **raises** the brake. The car went from braking 0 frames per lap to **7–37**, raised its top speed from 50 to about 60, and finished track 1001 in 25 s, where the driver before it got lost completely.

---

## Final results

The final driver on the 10 fixed test tracks, none of which it trained on:

| Track | Score | Lap | Lap time | Avg speed | Frames braking |
|---|---|---|---|---|---|
| 4004 | **900.3** | ✅ | 18.5 s | 53.1 | 15 |
| 7007 | 895.4 | ✅ | 19.5 s | 51.6 | 8 |
| 10010 | 892.5 | ✅ | 20.0 s | 46.4 | 11 |
| 5005 | 891.1 | ✅ | 20.4 s | 50.3 | 10 |
| 9009 | 888.3 | ✅ | 20.9 s | 45.4 | 7 |
| 8008 | 886.0 | ✅ | 21.5 s | 50.5 | 12 |
| 6006 | 878.3 | ✅ | 23.1 s | 48.0 | 9 |
| 2002 | 874.6 | ✅ | 23.6 s | 46.3 | 26 |
| 1001 | 867.1 | ✅ | 25.3 s | 47.8 | 37 |
| 3003 | 783.6 | ✅ | 42.1 s | 49.9 | 20 |
| **Average** | **875.7** | **10/10** | | | |

For comparison, the **World Models** paper (Ha & Schmidhuber, 2018), which first beat 900 on this game, compressed the image with a variational autoencoder and a recurrent network, then evolved a small controller on top with CMA-ES. This project gets within about 25 points of an average 900 with hand-made ray sensors and a single layer of 36 numbers.

---

## Files

```
car-racing-evolution/
├── 01-single-output/car_single_output.py   stage 1: discrete, one output
├── 02-five-outputs/car_five_outputs.py     stage 2: discrete, five outputs
├── 03-continuous/car_continuous.py         stage 3: continuous steering/gas/brake
├── 04-speed-shaping/car_speed.py           stage 4: time cost in the fitness
├── 05-ray-change/car_ray_change.py         stage 5: ray-change inputs + fixed test set
├── watch_car.py                            watch the final driver race
└── media/                                  milestone GIFs and MP4s
```

## Running it

Box2D has no ready-made Windows download for Python 3.14, so I used Python 3.13:

```
py install 3.13
py -3.13 -m pip install gymnasium box2d pygame-ce numpy
py -3.13 watch_car.py
```

(`pip install "gymnasium[box2d]"` tries to compile the old `box2d-py` package, which failed on Windows. The `box2d` package provides the same `Box2D` module, ready-made.)

`watch_car.py` opens a window and races the final driver on three unseen tracks, printing each score. The training files run on their own and print each generation's best score and weights. One generation of the later stages takes several minutes, because good drivers play full laps.

## References

- Gymnasium CarRacing-v3 documentation: https://gymnasium.farama.org/environments/box2d/car_racing/
- I. Rechenberg, *Evolutionsstrategie*, 1973. The (1+1)-ES and the 1/5 success rule.
- H.-P. Schwefel, *Numerical Optimization of Computer Models*, 1981. (μ+λ) evolution strategies.
- D. Ha and J. Schmidhuber, "World Models", 2018. https://worldmodels.github.io/
