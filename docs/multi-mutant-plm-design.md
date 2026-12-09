# 面向湿实验多突变上位性的蛋白质模型特化设计

本方案在通用预训练基础模型（主旗舰 PLM）之上，构建专用于真实湿实验多突变上位性（epistasis）预测与酶活性多位点组合优化的特化模型。整体设计遵循 [foundational-plm-theory.md](foundational-plm-theory.md) 的信息供需理论（InfoSD）与同相区跨尺度策略转移准则：不以纯公开榜刷分为目标，而是以“保住一阶单突变主效应、精准识别催化口袋高活性组合与补偿性上位性、高效驱动少量湿实验轮次外推”为核心准星，从主旗舰稳态检查点执行极简稳健的特化续训（Mid-training）。

---

## 一、低掩码条件分解与保一阶混合目标

固定掩码模型（`MLM-15%`）假设同一步被掩码位点条件独立，单次前向的边际相加强制令预测非加性上位性归零；全区间扩散模型（`MDM`）则将 85% 训练预算耗散在高腐蚀生成区，单参容量上限 $c_{\infty}$ 跌至 `0.27 bits/param`。真实酶工程多位点改造通常集中于催化口袋或底物通道周边的 $k \ll L$ 个残基，将条件分解收敛至低掩码区间 $m / L \in (0, 0.15]$ 既能精确建模多体耦合，又能保持高单参有效供给 $c(t)$，在由 `MLM-15%` 主模型切入特化续训时不跨越供需相变边界。

### 1. 链式条件分解与保一阶混合续训配方
设待测突变位点集合为 $M$（$|M| = k$），未变骨架为 $S_{\setminus M}$。沿排列 $\pi = (\pi_1, \dots, \pi_k)$ 每次揭晓 1 个位点并回填至上下文，仅凭标准 $V = 20$ 单残基输出头即可精确分解 $k$ 位点联合条件概率：

$$
\log P(S_M \mid S_{\setminus M}) = \sum_{t=1}^{k} \log p\bigl(s_{\pi_t} \;\big|\; S_{\setminus M},\, s_{\pi_{<t}}\bigr) \tag{1}
$$

对于催化口袋内的盐桥翻转、氢键网络重构与大小残基体积互换等补偿性符号上位性，野生型与目标多突变均为稳定活性态，而单突变中间态往往落入天然序列未见的碰撞或失活区（OOD）。先同时掩码 $M$ 抬升至训练期覆盖的边缘态 $S_{\setminus M}$ 再按式 (1) 逐步揭晓目标组合，可从物理路径上避开 OOD 中间态陷阱。

训练与留出评测无需串行展开 $k$ 步。设定 $k = \max(1, \lfloor 0.15 L \rfloor)$，抽取掩码数 $m \sim \mathrm{Uniform}\{1, \dots, k\}$ 与大小为 $m$ 的掩码子集 $M_m$（一半步数全局随机抽取以覆盖远距变构，一半步数按三维空间邻域或高注意力权重成团抽取以强化口袋协同），其单步平均交叉熵的数学期望严格等于式 (1) 对全排列平均后的单残基联合交叉熵 $H_{\mathrm{joint}}$：

$$
H_{\mathrm{joint}} = \mathbb{E}_{\pi}\!\left[\frac{1}{k}\sum_{t=1}^{k} -\log_2 p\bigl(s_{\pi_t} \;\big|\; S_{\setminus M},\, s_{\pi_{<t}}\bigr)\right] = \mathbb{E}_{m \sim \mathrm{Uniform}\{1,\dots,k\}}\,\mathbb{E}_{M_m \subseteq M}\!\left[\frac{1}{m}\sum_{i \in M_m} -\log_2 p(s_i \mid S_{\setminus M_m})\right] \tag{2}
$$

实证消融表明，真实多突变总方差中一阶单突变主效应占主导，且在 `35M` 规模叠加路径对称正则、口袋几何软化或连续化路由等复杂改造后整体双突变排序与 `NDCG@10%` 均出现回落。因此特化续训直接锁定极简稳健配方：
- 原装主干零新增参数：直接继承主旗舰 PLM 的主干、单残基 $V = 20$ 输出头、带随机丢弃与坐标热抖动的连续三维相对几何与同源读取通道。
- 全程保留几何辅助护栏 `aux_geom`：必须保持纯序列与多模态样本的埋藏度与长程接触辅助监督，防止低掩码率续训削弱深层几何表征。
- 保一阶混合序列目标：采用 `50%` 标准 `MLM-15%`（死守一阶主效应与词元监督效率不退化）叠加 `50%` 式 (2) 低掩码条件分解（`L0_PureGeom`，含局部口袋成团掩码），不引入无净收益的附加正则或额外模块。

### 2. 一阶与上位性信息正交账本
相对均匀先验 $H_0 = \log_2 20 = 4.322\;\mathrm{bits/res}$，记冻结测试子集 $M$ 全掩码（$m = k$）经标量温度校准后的单步交叉熵为 $H_{\mathrm{add}}^{\mathrm{cal}}$，式 (2) 经校准后的联合交叉熵为 $H_{\mathrm{joint}}^{\mathrm{cal}}$，总可复用增益正交闭合为一阶独立加和与多体协同上位性：

$$
\underbrace{H_0 - H_{\mathrm{joint}}^{\mathrm{cal}}}_{\Delta h_{\mathrm{reuse}}} \;=\; \underbrace{\big(H_0 - H_{\mathrm{add}}^{\mathrm{cal}}\big)}_{\Delta h_{\mathrm{add}}} \;+\; \underbrace{\big(H_{\mathrm{add}}^{\mathrm{cal}} - H_{\mathrm{joint}}^{\mathrm{cal}}\big)}_{\Delta h_{\mathrm{epi}}} \tag{3}
$$

留出集固定两套确定性子集分别核算：局部接触口袋账本 $\Delta h_{\mathrm{epi}}^{\mathrm{patch}}$（三维距离 `<8Å` 位点组，对应催化口袋直接协同）与远距耦合账本 $\Delta h_{\mathrm{epi}}^{\mathrm{distal}}$（三维距离 `>15Å` 位点组，对应变构与折叠稳定性耦合）。

---

## 二、验证与全量特化续训流程（Step 1–3）

遵循 [foundational-plm-theory.md](foundational-plm-theory.md) 第四节的等相区（Iso-$\eta$）与等相位（Iso-Phase）外推准则，特化续训按小规模机制核验至全量旗舰分叉三步推进：

1. Step 1（小尺度双池机制核验与续训对照，`2M–35M`）：在纯随机池核验低掩码目标相对 `MLM-15%` 无单参容量坍缩；在异质多折叠真值耦合池（`synthetic_gt_hetero`，含变长、多哈密顿量微环境、稀疏接触与三体热点）上同预算对比“由主模型 WSD 稳态点分叉续训”与“从零训练”，并在同一留出蛋白内同步考核耦合口袋真阳性上位性与条件独立无耦合位点组（$J_{ij} = 0, K_{ijk} = 0$）零假阳性阴性对照（已验证 WSD 分叉续训在三维条件下将二体上位性秩相关由 `0.731` 提至 `0.814`，大幅超越从零训练的 `0.615`，且无耦合阴性假阳性仅 `0.017`）。
2. Step 2（自然蛋白子集等相区验证，$M \in \{500, 1000, 2000\}$）：保持 $\eta(t) \le 1, \Delta_{\mathrm{cal}} \approx 0$，从主模型 WSD 稳态期（`70%–80%`）检查点分叉执行特化续训，核验末层几何探针与长程接触无回落、符号上位性 AUROC 与 `NDCG@10%` 相对原装主模型取得净增益；任何拟引入的新模块仅在强基座或已见家族高信噪比面板上证明可复现净收益后才予考虑。
3. Step 3（全量主旗舰 WSD 稳态点分叉特化续训）：直接从全量主旗舰（优先选用补齐天然野生型同源家族与百万级三维结构的开放语料轨道 B，以充分装载酶家族共进化耦合 $\Delta h_{\mathrm{family}}$）的 WSD 稳态期（`70%–80%`）检查点分叉，按保一阶混合配方续训约 `15%–25%` 真实非填充词元预算并完成退火，全程监控 $\Delta_{\mathrm{cal}} \le 0.25\;\mathrm{bits/res}$；如需剥离纯跨折叠物理耦合 $\Delta h_{\mathrm{shared}}^{\mathrm{cal}}$，可在零泄露轨道 A 上同步分叉对照。

---

## 三、面向湿实验酶改造的打分协议与少样本闭环

### 1. 共享排序对偶路径积分与分块步进
评估野生型 $S^{\mathrm{WT}}$ 与 $k$ 突变体 $S^{\mathrm{mut}}$（差异位点集 $M$，$|M| = k$）时，位点揭晓顺序 $\pi = (\pi_1, \dots, \pi_k)$ 统一由初始全掩码分布 $p(\cdot \mid S_{\setminus M})$ 按香农熵从小到大唯一确定（不接触未揭晓突变标签，在 $20^k$ 种组合上严格满足概率归一化 $\sum P_{\pi} = 1$ 且消除两分支路径分叉）：

$$
\Delta E_{\pi}(S^{\mathrm{mut}}) = \sum_{t=1}^{k} \left[\log p\bigl(s_{\pi_t}^{\mathrm{mut}} \;\big|\; S_{\setminus M},\, s_{\pi_{<t}}^{\mathrm{mut}}\bigr) - \log p\bigl(s_{\pi_t}^{\mathrm{WT}} \;\big|\; S_{\setminus M},\, s_{\pi_{<t}}^{\mathrm{WT}}\bigr)\right] \tag{4}
$$

对 $k \in \{2, 3\}$ 取全排列平均；对 $k \ge 4$ 取正反偶排列平均 $\Delta E(S^{\mathrm{mut}}) = \frac{1}{2}\bigl[\Delta E_{\pi}(S^{\mathrm{mut}}) + \Delta E_{\pi^{\mathrm{rev}}}(S^{\mathrm{mut}})\bigr]$ 以一阶抵消残余路径偏差。面对酶口袋组合饱和库（如 4 位点 $20^4$ 文库），共享同一棵揭晓前缀树与单次野生型基准实现百倍级推理加速；当极端样本满足 $k / L > 0.15$ 时，按三维或注意力接触图将 $M$ 聚为每块不超过 `12% L` 的子簇同步揭晓、远距子簇顺序步进，确保每步严格处于训练掩码分布内。

### 2. 湿实验 DBTL 少样本外推闭环（24–96 点外推高阶组合）
真实酶活性优化通常具备野生型三维活性口袋、同源序列（MSA）以及首轮 `24–96` 个单/双突变湿实验数据，目标是在下一轮合成中精准命中高活性 `3–8` 位点组合。冻结特化主干，将式 (4) 拆为一阶加和项 $\Delta E_{\mathrm{add}}(S) = \sum_{i \in M} \Delta E_{\{i\}}(s_i)$ 与多体上位性项 $\Delta E_{\mathrm{epi}}(S) = \Delta E(S) - \Delta E_{\mathrm{add}}(S)$，外层嵌套 3 参数单调两态 Boltzmann Sigmoid 链接函数 $g_{\theta}$ 以吸收酶活阈值悬崖与测定上下饱和界：

$$
\hat{y}(S) = g_{\theta}\bigl(\alpha_1 \Delta E_{\mathrm{add}}(S) + \alpha_2 \Delta E_{\mathrm{epi}}(S) + f_{\mathrm{GP}}(S)\bigr) \tag{5}
$$

其中 $f_{\mathrm{GP}}(S)$ 在突变位点冻结隐层差分上拟合轻量高斯过程残差并输出后验不确定性，直接支持按预期提升（EI）或上置信界（UCB）挑选下一轮湿实验待测突变体。

### 3. 湿实验导向评测基准与四赛道同口径对标
评测优先级直接锚定真实酶改造需求，弱化无意义的死突变底噪排序，突出高活性头部富集率与跨阶外推：
1. 酶活性多位点组合基准（ProteinGym 酶活性多突变子集、`TrpB`、`TEM-1`、`FolA`、`His3`）：优先汇报 **Top-24 / Top-96 高活性命中率**、`NDCG@10%`、按阶数 $k = 2, 3, 4, \ge 5$ 分层 Spearman $\rho_k$，以及补偿性符号上位性（双不利单突变组合后活性恢复）识别 AUROC。
2. 热力学折叠 $\Delta\Delta\Delta G$ 双突变循环（MegaScale 双突变子集与 ProThermDB）：在真实自由能尺度上检验物理耦合能，拆分为未见折叠与同源家族两栏。
3. 全组合高阶景观与少样本 DBTL 模拟（`GB1` $20^4$、`AAV2`、`GFP` 及 `FLIP` / `Kermut` 低阶到高阶划分）：模拟首轮 `24–96` 个 `1–2` 突变标签向 `3–8` 突变外推的头部命中率与校准不确定性。

评测双突变非加性残差时须剔除单突变已触及实验死突变底噪的样本，并同时对比线性单点加和 $\Delta E_{\mathrm{add}}$ 与最优一维单调变换 $g(\Delta E_{\mathrm{add}})$ 两个内部基线。外部对标按推理期实际外部供给（$B_{\mathrm{ext}}$）严格划分为四条同口径赛道：

| 对标赛道 | 推理供给条件 | 代表性外部基线 | 本方案在真实酶工程中的优势 |
| :--- | :--- | :--- | :--- |
| 纯序列零样本 | $B_{\mathrm{ext}} = 0$，无湿实验标签 | `ESM-C`、`ESM-2`、`AIDO.Protein-16B`、`Profluent E1 (0-homolog)`、`DPLM` | 保一阶混合低掩码特化续训 + 式 (4) 共享路径对偶积分 |
| 结构条件零样本 | $B_{\mathrm{ext}}^{\mathrm{3D}} > 0$（野生型酶结构），无标签 | `ProSST`、`SaProt`、`ESM-3`、`DPLM-2`、`ProteinMPNN` | 无量化连续三维相对几何读取 + 大规模共进化存储 + 口袋路径积分 |
| 同源 / 全模态零样本 | $B_{\mathrm{ext}}^{\mathrm{3D + MSA}} > 0$（酶结构 + 同源序列） | `AIDO.Protein-RAG-16B`、`VenusREM`、`PoET / PoET-2`、`Profluent E1 (K-homolog)`、`GEMME` | 双向宽窗口主干内部深度融合酶口袋几何与同源上下文，直接计算条件上位性 |
| 少样本酶活外推闭环 | `24–96` 条低阶标签 $\to$ `3–8` 突变推荐 | `Kermut`、`ProteinNPT`、`ConFit`、`MULTI-evolve` | 分离 $\Delta E_{\mathrm{add}}$ 与内化多体先验 $\Delta E_{\mathrm{epi}}$，以单调生物物理链接函数 $g_{\theta}$ + GP 驱动轮次优化 |
