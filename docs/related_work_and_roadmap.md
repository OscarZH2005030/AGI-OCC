# 相关论文精读笔记与实验路线（2026-11-28）

## 1. 论文笔记（读了 arXiv 摘要 + HTML 全文的方法部分）

### DWM: Separating World Effects from Actions in Latent World Models (2607.18715)
- **思路**：把转移拆成"动作不变的世界效应"（把当前动作换成零动作后仍会发生的变化）和"动作驱动的残差"。
- **方法**：辅助 world head + 归一化 world-contrastive 损失（让 world 分量在不同动作下保持**不变**）+ 正交约束 L_orth=|cos(z_w, z_a)|，两个分量相加预测完整转移。
- **环境**：PushT-W / Reacher-W / TwoRoom-W，单智能体，CEM 规划。全文无 opponent / multi-agent / adversarial。
- **与我们的关系**：
  - 相同点：都用"零动作"当反事实参照。
  - 方向相反：DWM 要让 world head 对动作**不敏感**并做分解；我们的 OAS 要让 latent 对对手动作**更敏感**。
  - 可借用：把我们的"对手效应"形式化为 Δz_opp = Δz(a_opp) − Δz(a_opp=stay)，这是 DWM 分解在多智能体上的自然推广。**审稿风险**：OAS ≈ "把 DWM 的零动作参照用在对手动作上"，必须靠多智能体特有的发现来区分。

### Delta-JEPA (2606.31232)
- **思路**：从相邻 latent 的差 Δz = z_{t+1} − z_t 反解执行的动作（LDAD），逼迫不同动作产生可区分的 latent 位移。
- **环境**：4 个视觉连续控制任务，单智能体。无 hinge / margin / 对手。
- **与我们的关系**：机制和 OAS 不同（逆模型 vs hinge 对比），都只针对 ego 动作。**最值得做的 baseline**：Opponent-LDAD，即从 Δz 反解对手动作。

### 结论：两篇都没有研究对手动作，OCC 的"问题"仍是空白；但"方法"层面的新颖性较弱，贡献要放在诊断和多智能体评测上。

## 2. 我们自己的实验给出的警示（重要）

1. **gap 指标可能不是功能性崩溃的度量。** `experiments/diag_output_sensitivity.py`（1 个种子，小规模）：

   | 模型 | latent gap_ad | 预测下一状态对"激进 vs 防守"的差异 / 真实差异 | 与真实差异的相关 |
   |---|---|---|---|
   | Decentralized | 0.000 | 0.00 | n/a |
   | Centralized | 0.007 | 0.84 | 0.44 |
   | OAS 单参考 | 0.05 | 0.80 | 0.39 |
   | OAS 多参考 | 0.63 | 0.84 | 0.35 |

   Centralized 在输出层已经对对手动作敏感，latent 余弦 gap 小只是度量问题（ReLU latent 的余弦被共享的大分量主导）。OAS 把 latent 拉开，但没有让预测更接近真实差异。**目前只有 Decentralized 是真正的崩溃，这一点是平凡的（它根本没有对手输入）。**
2. **闭环胜率饱和**（四个模型都 100%），**1 步决策 regret 差异很小**（0.02–0.04）。
3. 1 步 MPC 对 4 个对手候选取均匀平均，最优 ego 动作大概率不依赖对手动作，对手敏感性派不上用场。

→ 交接文档的核心主张"gap 越高规划越好"目前没有被支持，需要重新设计实验，而不是在现有设定上继续堆结果。

## 3. 路线（按优先级）

**P0. 换掉度量。**
- 以输出层/功能层指标为主：预测的下一状态对对手动作变化的响应与真实响应的比值和相关（见上），多步 rollout 的状态误差随步数的增长（ActSWM 的 step-drift 协议）。
- latent 余弦 gap 降为辅助诊断；补一个对尺度不敏感的指标（如 latent 差分的 CKA 或线性可解码对手动作的准确率）。

**P1. 让对手动作真正影响决策。**
- 规划器改成对手类型的**后验加权**：先根据最近 k 步对手动作推断类型，再对 WM 预测加权；或让对手动作可观测（Stackelberg）。
- 环境里加入需要"读懂对手"才能做对的目标。地形的资源点正好提供这个：争夺资源点时，对手是进攻、防守还是抢点，决定 ego 该争还是该躲。→ **地形（任务 1）不只是 Layer 2，而是让 OCC 变得重要的环境。**

**P2. 多步规划（任务 4）。** 5 步 CEM；对手动作的忽略会随 rollout 累积，这里才可能看到规划差异。

**P3. 公平的 baseline 对比。** Centralized、ActSWM-hinge（ego→opp）、DWM 式分解、Opponent-LDAD（Delta-JEPA 式）、我们的 OAS 与多参考 OAS。≥5 个种子并报告置信区间。

**P4. Layer 3（程序化地图泛化）。** 放在 P0–P2 站住之后。

## 4. 下一步具体动作
1. 把 `diag_output_sensitivity` 做成正式指标并入 `occ/evalcf.py`，用 5 个种子重跑 Layer 1（先确认上面的现象）。
2. 实现 Opponent-LDAD 和 DWM 式分解 baseline（各约 40 行）。
3. 实现地形 + 资源点，设计"读对手"的评测任务，再回头做 P1/P2。
