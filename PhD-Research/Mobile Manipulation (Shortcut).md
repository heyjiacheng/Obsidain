
- **Goal:** Leg policy handoff to manipulation policy
- **DDL:** 2027.03.01
- **Current:** Write introduction and relative work
- **Problem:** Not sure choose which way, "learning from in-distribution of manipulation policy" or "learning from roll out of manipulation policy"
- **Next Step:** None

### Experiment
- **Setup:** Unitree G1 in SIMPLE (MuJoCo physics, Isaac renders). Using Psi-0 as manipulation polciy.
- **Test layouts:** In rooms that Psi-0 never saw. Robot starts 1.0–1.8 m from the object.
- **Metric:** task success
- **Benchmark:**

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
|                    |        |      |      |       |      |               |


# Log


先确保VLA学到目标物体和机器人相对关系的，而不是场景和机器人的关系。在一个区域内，vla有不错的成功率。这时，只需要估计出目标pose，就能算出移动policy需要到的位置。

去和训练数据集里的图片和轨迹做匹配是不可取的，这样失去了vla的generalize的能力，本身vla是学会了一个区域内的的操作distribution。

移动vla按时间轴，会有不同的一定成功率的区域distribution，导航到最近的distribution。

其他都需要randomization，不能让model short cut.

改变桌子位置和形状，设置训练集和测试集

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

- 只把水龙头往桌子里移，桌子不动： 水龙头每远 1 cm，机器人只多走 0.2 cm，仍和平时一样停在离桌边约 33 cm 处。
- 只移动画出来的桌边（T1），物理不变： 桌边近 5 cm 及以上时 0/38 成功，50 次里有 18 次根本不起步；桌边远时，每远 1 cm 多走约 0.5 cm。
- 原因： 所有训练示范里水龙头都在桌边上，桌边位置始终标示水龙头有多深，策略学到了这个捷径。

观察到了这个问题，我在研究humanoid的loco-manipulation的policy因果。

逼迫策略寻找真正与动作共变的因果特征（水龙头）。
语言锚定目标向量，corss-attention 并挂载一个轻量级辅助预测头，显式回归目标物体相对于骨盆的三维坐标。
在仿真桌面上同时放置 $2\sim 4$ 个不同深度的常见操作物体（水龙头、马克杯、阀门、抽屉把手），随机指定语言指令操作其中一个物体，同时随机平移其他干扰物体和桌边位置。这逼迫 $\mathbf{z}_{\text{goal}}$ 学会：**“指令点名哪个物体，哪个物体的三维相对坐标才是唯一驱动步幅的因果变量”**。




