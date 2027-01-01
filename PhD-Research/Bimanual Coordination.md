- **Goal:** Enhance the capability of bimanual coordination
- **DDL:** 2027.01.15
- **Current:** make sure current manipulation policy fail because of bimanual coordination
- **Problem:** Haven't confirm coordination fail because of temporal coordination or spatial coordination.
- **Next Step:** None

### Experiment
- Spatial Coordination
	When manually moves one arm, another arm doesn't move along with the first srm.


# Log


### 1.1

check if cross-attention in BiCAT really works for bimanual coordination.

table 3 in BiCAT paper.

how to apply this machenisim to flowmatching?

In BiCAT tokenizer cross-attention, one arm can only see another arm previous action in one action chunk.

In BiCAT tokenizer decoder, one arm can see all action of another arm in one action chunk.

In BiCAT inference, right arm can see entire left arm action.


Get a ablation table:

```
Implement and verify four SmolVLA ablations:

A. Baseline: No action pretraining.
B. Action PT: Concatenated arm tokens, implicit joint denoising.
C. Action PT + Split Tokens: Independent denoising, no cross-arm attention.
D. Action PT + Split Tokens + Explicit Joint Denoising: Enable cross-arm attention.
```

### 12.30

How to learn action-only prior.

use exact BiCAT architucture in flowmatching for joint denoising (two arm cross attention).
then cancel cross-attention for single arm denoise.
The difference between them is coordination.

方法 B — Explicit Coordination Guidance, 要不要有cross arm atention？

预训练过程中，两个臂相互能不能看到？


### 12.15


Using architecture that equavalent to BiCAT, but on action expert (DP).

#### BiCAT tokenizer (to learn bimanual coordination prior)
- pre-train action expert on action only data, then fine-tune on normal data (mixture of video and action)
	- split token only
	- held plan (one arm can see another arm future plan)
	- two step denoise (left arm denoise to $\tau$, then right arm to $\tau$. finally, two arm both denoise to 1)
- add MLP after action expert that only absorb action data.


delete distractor.


Using RoboTwin, Diffusion Policy, on Place Bread Skillet bimanual task.



test handover
make architecture
build new task, take off bottle cap

training:
make a trigger on vr controller to start bimanual coordination.
make variation on one arm, and force one arm to condition on that variation.

use RTC to let left arm plan attend on right arm plan.
train on robodojo.

simplify problem, check coordinate from first frame


psi-0这个vla工作，我现在想要分别输出左右手臂的action chunk，因为我想要两只手臂有不同长度的action chunk size, 背后的需求是，一只手在做任务时要协调另一只手，研究问题：  
如何让双臂 VLA ，每只手单独规划输出动作，同时利用另一只手正在执行的计划保持协调？  
研究 idea：  
分别生成动作：共享同一个 VLM，分别输出左右臂的 action chunk。分别决定重规划时刻：每只手自适应决定执行多少步后重新规划，允许左右臂的更新频率不同。根据另一只手的计划生成动作：重新规划时，同时读取当前观测和另一只手尚未执行完的动作计划，生成与其配合的新动作。例如：左手拿瓶子，就执行较长的 action chunk；右手拧瓶盖，更频繁地重新规划（较短的action chunk），并根据左手接下来的动作调整自己的动作。

我的方案可以概括为 **cross-arm RTC**：右手重规划时，把左手还没执行完的 chunk 当作已经固定的条件，在这个条件下生成右手的新 chunk。

three points tracking? or joints?




