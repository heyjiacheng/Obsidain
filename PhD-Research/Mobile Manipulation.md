
- **Goal:** Navigate to handoff to manipulation policy
- **DDL:** 2027.03.01
- **Current:** Write introduction and relative work, update Lak RL work on roll out.
- **Problem:** Not sure choose which way, "learning from in-distribution of manipulation policy" or "learning from roll out of manipulation policy"
- **Next Step:** None

### Experiment
- **Setup:** Unitree G1 in SIMPLE (MuJoCo physics, Isaac renders). Using Psi-0 as manipulation polciy.
- **Test layouts:** In rooms that Psi-0 never saw. Robot starts 1.0–1.8 m from the object.
- **Metric:** task success
- **Benchmark:**

| Method             | Faucet | Oven | Door | Chair | Mean | Runs per task |
| ------------------ | ------ | ---- | ---- | ----- | ---- | ------------- |
| Training data      | 0.37   | 0.07 | 0.57 | 0.87  | 0.47 | 30            |
| Mean pose          | 0.27   | 0.00 | 0.67 | 1.00  | 0.48 | 30            |
| Median pose        | 0.26   | 0.04 | 0.56 | 0.90  | 0.44 | 50            |
| MoFlo              | 0.28   | 0.00 | 0.58 | 0.64  | 0.38 | 50            |
| N2M                | 0.26   | 0.22 | 0.50 | 0.54  | 0.38 | 50            |
| Rollout RL         | 0.16   | 0.04 | 0.42 | 0.44  | 0.49 | 50            |
| In-distribution RL | 0.10   | 0.04 | 0.42 | 0.42  | 0.25 | 50            |
| Mobi-π             | 0.06   | 0.00 | 0.46 | 0.44  | 0.24 | 50            |
|                    |        |      |      |       |      |               |


### Log

Can the internal representations of a frozen VLA, read at the navigation-to-manipulation handoff before any manipulation action is executed?


what latent change of vlm, when change camera position.
x axis with camera position, y axis with latent.
how it compare to dino.

能否利用冻结 VLA 的内部表征，预测它在当前站位的操作成功率，从而决定何时从 navigation 切换到 manipulation？

does channel deleteed with token heatmap?  

做一张可信的“站位—成功率”图，验证一个能实际用于选位的信号。

inference on different steps. 
train vla-probe of how it moves.

put vlk before why starting pose matter, vlk scene is static

N2M just learns the density of success pose, not probability of success. Every new task, need to rollout serveral times and human supervision.

problem should humanoid specific, standing pose should consider force that affect balance.

jepa: the goal image is from dataset, current image is now. how to sample an action to get to that goal image. since RL will have generlization problem.

先确保VLA学到目标物体和机器人相对关系的，而不是场景和机器人的关系。在一个区域内，vla有不错的成功率。这时，只需要估计出目标pose，就能算出移动policy需要到的位置。

去和训练数据集里的图片和轨迹做匹配是不可取的，这样失去了vla的generalize的能力，本身vla是学会了一个区域内的的操作distribution。

移动vla按时间轴，会有不同的一定成功率的区域distribution，导航到最近的distribution。


make object grid, 5 samples for each points, 3cm. (see how much time)
make robot grid, bigger grid; 

see if I can replay trajectories, capture frame in-between:
rendered frame in-between is different, action is same.


read jepa, and confirm

  

除了target object and table edge

其他都需要randomization，不能让model short cut.

改变桌子位置和形状，设置训练集和测试集

先测试原先的checkpoint

Make testing dataset, change variable one by one (geometory, scene, table)
- move both object, robot and edge (in same room same table). see is it maintain performance?
- Only change scene (unseen scene).
- Only change table (unseen shape).

Making training data:
80 (random variation) vs 400 (all variation)

# 10.19

Did success check (hand touch, only rotate faucet to right).


 separate x and y axis shift.
 another exp, bigger x, make it non-collide, see the trend
 only make width bigger, bigger for each side, and both side

# 10.21

**Initial Tests**
- **Baseline:** Standard in-distribution randomizations (lighting, texture, distractors, target position).
- **Table Shortcut:** Shift table along the $y$-axis; change table width (narrower and wider).
- **Room Shortcut:** Move or rotate the robot, table, and faucet together in the room.

**New Table Tests (Robot & Faucet Fixed)**
- **Physical $x$-shift:** Small depth shift where the faucet stays reachable without table collision.
- **Visual-only $x$-shift:** Larger depth shift where the protruding table part is **non-collidable**.
- **Side-by-Side Width:** Expand table width on the **left only**, **right only**, and **both sides**.

**Eval**
- **Success Rule:** Robot **hand-only** contact + turn faucet **right** only.

# 10.22

observation:
- When table edge is close to robot, robot stop walking. 
- No matter target object move, robot always keep a distance with edge.

I guess:
leg movement is depending on edge, not with target object.

target:
leg movment should let base move to a in-distribution position (target object should within a range in front of the robot, so that manipulation policy can run). 



Use simulation data to teach the model that the VLA should not only be close to the edge but also maintain a certain distance from the target object.
You can generate data showing leg movements in coordination with the target object (while the table remains stationary), use language to specify the target object’s position for reinforcement, and collect only the small amount of data needed on the actual device.

add experiment:
fix target object, only change table in x-axis.

make a table of pros and cons of:
- middel policy find a stand pose, by roll out vla or something
- middel policy stand toward target object, but fine-tune vla a lot with target object distance


contributions:
1. corse to fine navigation
2. corse to fine RL policy reward from vla
3. fine-tune vla to focus on relationship between robot and target object.


## 3

在仿真做了些vla （humanoid vla: psi-0）实验，vla策略并不只看水龙头相对机器人的位置。

1. 走多远看的是桌边，不是水龙头。

- 只把水龙头往桌子里移（F1），桌子不动： 水龙头每远 1 cm，机器人只多走 0.2 cm，仍和平时一样停在离桌边约 33 cm 处。
- 只移动画出来的桌边（T1），物理不变： 桌边近 5 cm 及以上时 0/38 成功，50 次里有 18 次根本不起步；桌边远时，每远 1 cm 多走约 0.5 cm。
- 原因： 所有训练示范里水龙头都在桌边上，桌边位置始终标示水龙头有多深，策略学到了这个捷径。

观察到了这个问题，我在研究humanoid的loco-manipulation的policy因果。

逼迫策略寻找真正与动作共变的因果特征（水龙头）。
语言锚定目标向量，corss-attention 并挂载一个轻量级辅助预测头，显式回归目标物体相对于骨盆的三维坐标。
在仿真桌面上同时放置 $2\sim 4$ 个不同深度的常见操作物体（水龙头、马克杯、阀门、抽屉把手），随机指定语言指令操作其中一个物体，同时随机平移其他干扰物体和桌边位置。这逼迫 $\mathbf{z}_{\text{goal}}$ 学会：**“指令点名哪个物体，哪个物体的三维相对坐标才是唯一驱动步幅的因果变量”**。


only table top, change edge

it's wrong to navigate to latent of VLM, finetune on one task, doesn't change VLM parameter.

la case:
given a table top manipulation vla,
probe weighted attention on vlm latent.
 - weighted by q_a * k_p
 - n layer hidden state [T, D]
 - pool -> z (D dimension, one frame one vector), just use the first frame
 - (optional) do PCA
 - clustering in different position, should have one cluster (vla find familiar)
see does it classify 0-1 in different position in 2d map.

把文章写了

stick on patch level vla.

test more scene, even out of distribution

not use first frame, use the frame when walking instead.

RL explore with reward from VLA latent. 
The VLA latent using image token at 8th layer, compare current image with first frame image feature.


action space of RL will be (x, y, rotation, execution[0,1])
training: whether execution starts, it will use the function of in-distribution. Otherwise, it doesn't use this function each step (only when RL decide to use, by trigger execution). Only when execution triggers, then it needs to use Issac rendering.
when inference, no need for in-distribution function.


Presentation:

1. Title
	- Navigate into distribution of VLA, and maintain success rate
2. Problem
	- Mobile Manipulation unstable observation.
	- Larger action space compare to manipulation.
	- Expensive to collect data
3. Map of field (end-to-end) 
	- Example: psi-0, VLK
	- Architecture of them
4. Map of the field (decoupled)
	- Example: Mobi-pi, N2M
	- Architecture of them
5. Why decoupled
	- data efficiency, teleoperate whole body locomotion and manipulation is hard.
	- Introduce VLA achivement in manipulation

keep first 5 brief more like a recap

6. Evaluation
	- humanoid simulation environment (benchmark)
	- Like Mobi-pi Metrics
7. Our Pipeline
8. 0 to coarse navigation
	- 3D Sementic Map
9. coarse to fine navigation
	- RL with VLA in-distribution score reward
	- RL decide when to execute VLA
10. VLA manipulation with humanoid G1
	- show RL video with VLA handoff
11. Current Challenge
	- VLA in-distribution score correlation with success rate is bad
	- RL sim-to-real
12. Plan
	- IROS (2027.03.01)


median pose than mean pose
check the experiment table

| Method             | Faucet | Oven | Door | Chair | Mean | Runs per task |
| ------------------ | ------ | ---- | ---- | ----- | ---- | ------------- |
| Perfect MoFlo      | 0.37   | 0.07 | 0.57 | 0.87  | 0.47 | 30            |
| Mean pose          | 0.27   | 0.00 | 0.67 | 1.00  | 0.48 | 30            |
| Median pose        | 0.26   | 0.04 | 0.56 | 0.90  | 0.44 | 50            |
| MoFlo              | 0.28   | 0.00 | 0.58 | 0.64  | 0.38 | 50            |
| N2M                | 0.26   | 0.22 | 0.50 | 0.54  | 0.38 | 50            |
| Rollout RL         | 0.16   | 0.04 | 0.42 | 0.44  | 0.27 | 50            |
| In-distribution RL | 0.10   | 0.04 | 0.42 | 0.42  | 0.25 | 50            |
| Mobi-π             | 0.06   | 0.00 | 0.46 | 0.44  | 0.24 | 50            |

## Setup

- **Simulator and policy:** Unitree G1 in SIMPLE (MuJoCo physics, Isaac images). Psi0's four released checkpoints, frozen.
- **Test layouts:** In rooms that Psi0 never saw. Each has one far start, 1.0–1.8 m from the object.
- **Protocol:** the method picks a base pose from the far start.
- **Metric:** Psi0's task success per layout.

## Methods

|                    |                                                                                                                           |                                                                                                                      |                                                                                                                     |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Method             | Input                                                                                                                     | How it picks the pose                                                                                                | Learned from                                                                                                        |
| Perfect MoFlo      | True object pose                                                                                                          | Start pose of the source demonstration, kept relative to the object                                                  | Nothing: the upper bound for MoFlo                                                                                  |
| Median pose        | True object pose                                                                                                          | Per-coordinate median of the 99 demonstration starts in the object's frame                                           | Nothing                                                                                                             |
| Mean pose          | True object pose                                                                                                          | Mean of 10 evaluation-set starts; the robot ends 4–6 cm from the median                                              | Nothing                                                                                                             |
| MoFlo              | Head-camera point cloud, plus a reference cloud from a demonstration's first frame in place of the paper's language input | Flow matching on frozen Point-BERT features, one prediction                                                          | Demonstration start poses, with views from training rooms                                                           |
| N2M                | Head-camera point cloud                                                                                                   | Official code: predicts a distribution of base poses and takes the most probable valid one                           | 20 successful Psi0 rollouts per task                                                                                |
| Mobi-π             | Rendered head-camera views of candidate poses                                                                             | Searches 3,000 poses per layout and keeps the view most similar to the demonstrations' first frames in DINO features | No training                                                                                                         |
| Rollout RL         | Head-camera depth, an occupancy grid and the task instruction                                                             | A policy moves the base step by step and decides where to stop                                                       | Reward from a pose model fitted to Psi0 rollout outcomes                                                            |
| In-distribution RL | Same as rollout RL                                                                                                        | Same policy and training recipe                                                                                      | Reward from Psi0's in-distribution signal: how closely the view matches its training first frames. No Psi0 rollouts |


