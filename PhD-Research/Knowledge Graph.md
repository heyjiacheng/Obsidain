
1. What it delete?
2. Why it can delete?
3. What become worse?
4. On what robot?

# Efficiency

VLA-Cache:
- reuse visual token from static pixels (low attention score)
- images not change much between adjacent frames
- camera not moveable
- tabletop, simulation

Training-time RTC：
- add d on-flight action in flow-matching
- flow matching allows non-noisy action
- hard action prefix cause blindly follow trajectory
- tabletop, real

Latent Bridge:
- compute VLM every 4 steps
- feature not change much between adjacent frames
- not reactive to new situation
- tabletop, simulation

Reactive Real-time Flow Policies
- asynchronous action denoise
- different noise level at the same denoise step
- denoise when new observation not arriving
- tabletop, real


## 轻量化架构设计
### 小型化骨干
- smolvla
### 线性复杂度
- robomamba
### 动作头
- vla adapter
### MoE 稀疏激活


## 推理加速

### 动作token
- FAST
- VQ-VLA
### 投机与并行解码
- Spec-VLA
- SpecPrune-VLA
- openvla-OFT
### Token 复用
- VLA Cache

## WAM 与世界模型的效率

### 视频扩散因果化 
- Dreamdojo (self-forcing)




视频里读动作表征
双臂


两指的转五指  优化





# Humanoid Policy

Psi-0
- pre-training only on human ego-centric data, no robot data
- ego centric motion close to robot motion
- no zero-shot ability
- humanoid, real

GR00T:
Pi-0.5


SONIC
- Interface for different policy plug-in
- 64 dimensional code book can represent humanoid motion

OpenHLM:
Omniretarget:
VLK:




