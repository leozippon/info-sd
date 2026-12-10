# 蛋白质基础模型的信息供需理论（InfoSD）

信息供需理论（InfoSD）在全局比特尺度上刻画数据信息需求与模型有效供给之间的平衡，用来解释并指导基础模型的参数定容、训练目标选择、结构设计、外部条件输入与训练策略。直观推导见 [information-supply-demand-primer.md](information-supply-demand-primer.md)，下游任务特化续训见 [downstream-plm-design.md](downstream-plm-design.md)，完整实验记录见 [manuscript-cn.md](manuscript-cn.md)。

---

## 一、理论框架

### 1. 信息供需方程
经典信源编码假定数据分布已知，只衡量单条序列的熵率；基础模型面对未知分布，必须从包含 $N$ 条序列、覆盖 $M$ 个独立超家族（去重词元总数 $D$）的语料中同时学习共享规律并压缩样本。结合信源编码与最小描述长度（MDL）原理，语料的总信息需求 $K$ 与模型的信息供给 $\mathcal{S}$ 在全局比特（$\mathrm{bits}$）尺度上满足：

$$
\begin{gathered}
K \;=\; \underbrace{\overbrace{K_{\mathrm{shared}}}^{\text{跨折叠共享 } O(1)} \;+\; \overbrace{K_{\mathrm{family}}}^{\text{家族约束 } O(M^{\alpha})}}_{K_{\mathrm{reuse}}} \;+\; \underbrace{K_{\mathrm{individual}}}_{\text{个体细节 } O(N)}, \\
\mathcal{S} \;=\; \underbrace{c\, P}_{\text{参数有效供给}} \;+\; \underbrace{B_{\mathrm{ext}}}_{\text{外部条件供给}}
\end{gathered} \tag{1}
$$

信息需求由三部分组成：全库只需表示一次的跨折叠共享规律 $K_{\mathrm{shared}}$、在同源成员间复用的超家族约束 $K_{\mathrm{family}}$（两者合称可复用需求 $K_{\mathrm{reuse}} = K_{\mathrm{shared}} + K_{\mathrm{family}}$），以及扣除全部共享规律后逐条累加的个体细节 $K_{\mathrm{individual}}$。信息供给由参数容量与推理期外部输入共同决定：$P$ 为与容量测定口径一致的参数量（全总参口径包含嵌入层、主干与稀疏专家或查表参数；分析稠密主干或计算量时单独区分核心参数 $P_{\mathrm{core}}$ 与激活参数 $P_{\mathrm{active}}$），$c$ 为给定结构、训练目标与训练预算下的单参有效容量（$\mathrm{bits/param}$，充分收敛极限记为 $c_{\infty}$），$B_{\mathrm{ext}}$ 为推理期外部输入所替代的规则比特数。

### 2. 两类度量尺度
理论分析与实验评测严格区分全局表示成本与单残基预测熵率两个尺度：

| 度量尺度 | 单位与依据 | 核心符号 | 物理含义 |
| :--- | :--- | :--- | :--- |
| 全局表示层 | $\mathrm{bits}$（MDL 描述长度） | $K_{\mathrm{shared}}, K_{\mathrm{family}}, K_{\mathrm{individual}}, K_{\mathrm{reuse}}, K$；$c, c_{\infty}, B_{\mathrm{ext}}, \mathcal{S}$ | 去重规律的表示成本与模型参数的物理存储容量 |
| 单残基熵率层 | $\mathrm{bits/res}$（条件交叉熵） | $H_0, L_T, L_H, L_F, L_F^{\mathrm{cal}}, \Delta_{\mathrm{cal}}$；$\Delta h_{\mathrm{shared}}, \Delta h_{\mathrm{family}}, \Delta h_{\mathrm{reuse}}, \Delta h_{\mathrm{individual}}, b_{\mathrm{ext}}$ | 模型在三类样本上的平均交叉熵、相对均匀先验 $H_0$ 的预测增益与外部条件增益 |

将单残基预测增益在语料总词元数 $D$ 上求和，得到累计预测节省量 $B_{\mathrm{corpus}} = D \cdot \Delta h$。它衡量的是同一套可复用规律 $K_{\mathrm{reuse}}$ 在海量同源序列上反复使用所省下的总预测比特。由于包含同源复用倍数，$B_{\mathrm{corpus}}$ 远大于规律本身的表示成本；$B_{\mathrm{corpus}}/P$ 只是单参预测复用比，既不等于单参物理容量 $c$，也不能把 $D \cdot \Delta h$ 当作 $K_{\mathrm{reuse}}$ 代入定容公式。

---

## 二、信息需求

### 1. 三层信息需求

| 需求成分 | 规模阶数 | 生物与物理含义 | 增长与迁移特点 |
| :--- | :---: | :--- | :--- |
| 共享规律 $K_{\mathrm{shared}}$ | $O(1)$ | 跨折叠通用的氨基酸统计语法、立体化学与疏水折叠规律 | 近似常数，较小容量即可学满并迁移到陌生折叠 |
| 家族约束 $K_{\mathrm{family}}$ | $O(M^{\alpha})$（$0<\alpha<1$） | 超家族位点保守性、共进化耦合与功能偏好 | 不同折叠复用局部结构基序，随家族数亚线性增长 |
| 个体细节 $K_{\mathrm{individual}}$ | $O(N)$ | 扣除共享与家族规律后的中性漂变与单序列特有变异 | 随样本数线性增长，无法跨样本迁移 |

可复用规律与个体细节的边界取决于推理期给定的条件：仅输入序列时，缺少三维骨架、同源对齐或配体信息而显得随机的变异，在推理期补入相应外部条件后就会变成可预测的条件规律。

### 2. 预测增益分解
在严格去污染的训练集（$T$）、同家族未见同源集（$H$）与未见折叠集（$F$）上，记同一似然协议下的平均交叉熵分别为 $L_T, L_H, L_F$（$\mathrm{bits/res}$）。相对词表大小为 $V$ 的均匀先验熵 $H_0 = \log_2 V$（单残基词表 $V = 20$ 时 $H_0 \approx 4.3219\;\mathrm{bits/res}$），训练集总预测增益可分解为：

$$
H_0 - L_T \;=\; \underbrace{\overbrace{\big(H_0 - L_F\big)}^{\Delta h_{\mathrm{shared}}} \;+\; \overbrace{\big(L_F - L_H\big)}^{\Delta h_{\mathrm{family}}}}_{\Delta h_{\mathrm{reuse}} \;=\; H_0 - L_H} \;+\; \underbrace{\big(L_H - L_T\big)}_{\Delta h_{\mathrm{individual}}} \tag{2a}
$$

其中 $\Delta h_{\mathrm{reuse}} = \Delta h_{\mathrm{shared}} + \Delta h_{\mathrm{family}} = H_0 - L_H$ 是可迁移到新同源序列的总可复用增益，迁移到陌生折叠时仅保留 $\Delta h_{\mathrm{shared}}$。

### 3. 输出温度校准
式 (2a) 衡量模型在三类样本间的表观预测差距。为排除输出层过自信（logit 范数膨胀）引起的额外交叉熵损失，对未见折叠输出 logits 做标量温度缩放，分离出校准后交叉熵与校准误差：

$$
L_F(1) \;=\; \underbrace{\min_{T > 0} L_F(T)}_{L_F^{\mathrm{cal}}} \;+\; \Delta_{\mathrm{cal}}, \qquad \Delta_{\mathrm{cal}} \ge 0, \qquad \Delta h_{\mathrm{shared}}^{\mathrm{cal}} \;=\; H_0 - L_F^{\mathrm{cal}} \tag{2b}
$$

只缩放输出层权重就能改变 $\Delta_{\mathrm{cal}}$ 而不影响隐藏层表征，因此评测时必须将输出似然排序、冻结表征线性探针（如各层埋藏度与接触预测）与实际序列生成分开检验，以区分输出读出失准与内部几何丢失。

---

## 三、信息供给

### 1. 单参容量测定
在总熵满足 $D_{\mathrm{rand}} H_0 > c_{\infty} P$ 的独立均匀随机序列池（$K_{\mathrm{reuse}} = 0$，真实熵率恒为 $H_0 = \log_2 V$）上，训练交叉熵低于 $H_0$ 的每一比特都只能靠参数 $P$ 物理记住。由此定义单参有效容量 $c$（充分收敛极限记为 $c_{\infty}$）：

$$
c \;=\; \frac{D_{\mathrm{rand}}\,\big[H_0 - L_T\big]_+}{P} \tag{3a}
$$

因为 $L_T \ge 0$，模型最多记住整个随机池（$c \le D_{\mathrm{rand}} H_0 / P$）。只有当随机池总熵远大于模型容量（$D_{\mathrm{rand}} H_0 \gg c_{\infty} P$）时，才能测出真实的单参上限 $c_{\infty}$。在这一数据充分区间内，$c_{\infty}$ 不随参数规模、数值精度、权重衰减或优化器（如 `Muon`）明显改变，可以作为给定架构与训练目标的容量标尺。

### 2. 训练目标与泛化窗口
记训练轮数 $E$ 为累计训练词元数与语料去重词元数 $D$ 之比；在同一受控结构化语料上，将习得共享规律 $\Delta h_{\mathrm{shared}}$ 的收敛轮数记为 $E_{\mathrm{gen}}$、个体记忆 $\Delta h_{\mathrm{individual}}$ 明显显现的起始轮数记为 $E_{\mathrm{mem}}$，定义泛化窗口 $W$：

$$
W \;=\; \frac{E_{\mathrm{mem}}}{E_{\mathrm{gen}}} \tag{3b}
$$
- 自回归目标（`AR`）每次面对固定前缀，最容易记住单条序列，单参容量 $c_{\infty}$ 最高，但安全窗口 $W$ 最窄且缺少双向共进化信息；
- 从部分掩码（`MLM`）到全区间随机掩码（`MDM`），同一序列每轮的掩码位置都在变化，死记硬背的难度大增，导致 $c_{\infty}$ 逐步下降而窗口 $W$ 明显变宽。因此，同样的扩容在宽窗口目标下有助于学到更多可复用规律，在窄窗口且容量富余时反而容易提前过拟合、导致性能下降。

### 3. 外部条件供给
推理期直接提供三维结构或同源序列等外部条件 $Z$ 时，单残基交叉熵进一步降低 $b_{\mathrm{ext}} = L(X_{\mathrm{mask}} \mid X_{\mathrm{obs}}) - L(X_{\mathrm{mask}} \mid X_{\mathrm{obs}}, Z)$。在全局尺度上，这相当于替参数承担了 $B_{\mathrm{ext}}$ 比特的规则存储，使有限参数可以集中用于编码外部输入未覆盖的规律。

---

## 四、模型设计与参数定容

### 1. 词表与输入输出
输入输出接口的设计遵循四条原则：
1. 单残基词表：在总参数量 $P$ 固定时，采用单残基氨基酸词表（$V = 20$）可避免大子词或多肽嵌入表占用主干参数，并保持残基与三维坐标一一对应。
2. 条件输入与联合输出分离：附加模态作为推理条件输入时提供 $B_{\mathrm{ext}}$ 减轻参数负担；若将高熵离散结构码本与氨基酸混入同一词表联合输出，则会增加总预测需求并挤占序列容量。
3. 连续几何输入：由数据处理不等式，连续刚体不变相对几何输入比离散结构码本保留更多结构信息；训练期加入模态随机丢弃与微小坐标扰动，可避免模型依赖静态坐标捷径。
4. 训练期几何辅助预测头：仅在训练期挂载轻量连续几何预测头（如残基埋藏度与接触距离），能把末层梯度秩拓宽到单点分类单纯形（秩 $V - 1$）之外，保护深层几何表征且不增加推理参数。

### 2. 主干网络结构
主干结构沿计算深度、跨层路由与稀疏存储三个方向分工：

| 结构方向 | 代表机制 | 对参数 $P$ 与容量 $c$ 的作用 | 设计定位 |
| :--- | :--- | :--- | :--- |
| 计算深度复用 | 权重共享循环层（`Looped`） | 不改变 $P$ 与 $c_{\infty}$，增加前向计算深度 | 在参数受限或强高阶耦合任务中深化规律提取，不放大噪声记忆上限 |
| 跨层残差路由 | 注意力残差与多流路由（`AttnRes` / `mHC`） | 不改变参数量，增强深层对中浅层特征的读取 | 隔离中层三维几何表征与末层词元输出头，减少过拟合时的几何丢失 |
| 稀疏参数扩展 | 稀疏专家（`MoE`）与局部查表（`Engram`） | 保持激活参数 $P_{\mathrm{active}}$ 不变，扩大总参 $P$ | 在高家族多样性（高 $M$）与宽窗口目标下，低算力成本扩充家族容量 |

### 3. 需求测定
记固定语料与训练预算下，可复用增益 $\Delta h_{\mathrm{reuse}}(P)$ 达到渐近上限 $\Delta h_{\mathrm{reuse}}^{\infty}$ 固定高分位（$1 - \varepsilon$）的实测饱和容量为 $P_{\mathrm{sat}}$，并将亚线性家族需求写作幂律 $K_{\mathrm{family}}(M) = A M^{\alpha}$（$0 < \alpha < 1$，$A$ 为基准超家族的特征比特量）。可复用需求 $K_{\mathrm{reuse}}$（$\mathrm{bits}$）通过两种无需经验换算常数的方法测定：
- 容量饱和法：在固定去重词元量 $D$ 与训练轮数 $E$ 的递增家族子集（$M_1 < M_2 < \dots$）上，用已知单参容量 $c_A$ 的基准模型测出饱和容量 $P_{\mathrm{sat}, A}(M)$，直接由 $K_{\mathrm{reuse}}(M) = c_A\,P_{\mathrm{sat}, A}(M) = K_{\mathrm{shared}} + A M^{\alpha}$ 拟合参数。
- 单遍序贯编码长度法（Prequential MDL）：沿足容探测模型的首遍在线训练轨迹（$E \le 1$，单样本不重复以排除 $K_{\mathrm{individual}}$ 记忆），将参数更新前的在线交叉熵 $L_{\mathrm{online}}(u)$ 相对收敛平台 $L_{\infty}$ 的超额编码长度对已见词元数 $u$ 积分：

$$
K_{\mathrm{preq}} \;=\; \int_{0}^{D} \big[\,L_{\mathrm{online}}(u) - L_{\infty}\,\big]_+\,du \tag{4a}
$$

规律一旦学会，后续同源序列的在线损失即贴近 $L_{\infty}$ 而不再增加面积，因此式 (4a) 直接以 $\mathrm{bits}$ 给出包含优化路径开销的需求上界，与容量饱和法互相校验。

### 4. 参数定容
对净可复用需求为正的任务，定义无量纲供需比 $\eta$ 为有效参数供给与净可复用需求之比；令 $\eta = 1$ 得到供需匹配参数规模 $P^*(M)$，并以校准误差阈值 $\Delta_{\mathrm{cal}} \le \Delta_{\mathrm{cal}}^*$ 约束校准运行区：

$$
\eta \;=\; \frac{c\, P}{\big[\,K_{\mathrm{reuse}}(M) - B_{\mathrm{ext}}\,\big]_+}, \qquad P^*(M) \;=\; \frac{\big[\,K_{\mathrm{shared}} + A M^{\alpha} - B_{\mathrm{ext}}\,\big]_+}{c}, \qquad \Delta_{\mathrm{cal}} \;\le\; \Delta_{\mathrm{cal}}^* \tag{4b}
$$

有限训练预算下，式 (4b) 中的 $c$ 取对应预算下标定值（充分训练取 $c_{\infty}$）。$\eta = 1$ 是边际容量由吸收可复用规律转向吸收个体细节的匹配点：$\eta \ll 1$ 时模型欠容；超过 $\eta \approx 1$ 后，宽窗口校准模型（$\Delta_{\mathrm{cal}} \ll \Delta_{\mathrm{cal}}^*$）的可复用增益平滑逼近 $\Delta h_{\mathrm{reuse}}^{\infty}$，而窄窗口过容模型则会越过 $\Delta_{\mathrm{cal}}^*$ 发生退化。传统算力缩放律（$P \propto C^{a}$）忽略目标单参容量 $c$、外部条件 $B_{\mathrm{ext}}$ 与亚线性家族需求 $A M^{\alpha}$，因而在低容量目标上易欠容，在多轮窄窗口目标上易过拟合。

在同一纯序列语料（$B_{\mathrm{ext}} = 0$）上更换单参容量不同的模型配置 $A, B$ 时，语料需求 $K_{\mathrm{reuse}}$ 不变而 $c_A, c_B$ 由随机池独立测得，两者饱和容量满足反比关系，归一化学习曲线也在 $\eta$ 轴上重合（对于无陡峭拐点的长尾渐近曲线，该反比关系等价表现为相同增益水平下的参数水平平移 $P_B / P_A = c_A / c_B$）：

$$
\frac{P_{\mathrm{sat}, B}}{P_{\mathrm{sat}, A}} \;=\; \frac{c_A}{c_B}, \qquad \frac{\Delta h_{\mathrm{reuse}}(P)}{\Delta h_{\mathrm{reuse}}^{\infty}} \;=\; \Phi(\eta) \tag{4c}
$$

### 5. 模型设计流程
构建新基础模型按三步执行：
1. 小规模标定与架构筛选：在固定小参数规模下，用纯随机池测定候选目标与架构的单参容量 $c$，并在受控数据上比较泛化窗口 $W$、可复用增益与深层几何保持率，选定训练目标、输入输出接口与主干结构。
2. 子集需求估计与参数定容：在去污染的递增家族自然子集上测定 $K_{\mathrm{reuse}}(M) = K_{\mathrm{shared}} + A M^{\alpha}$（并用单遍序贯编码长度交叉核验），代入式 (4b) 提前确定全量模型的目标规模 $P^*(M)$。
3. 全量预训练与留出集监控：按选定结构与目标规模启动训练，在留出集上持续跟踪可复用增益变化与校准误差 $\Delta_{\mathrm{cal}} \le \Delta_{\mathrm{cal}}^*$。

检验理论预测能力时遵循三项盲测准则：（i）需求盲测，固定去重词元量 $D$ 与轮数 $E$，仅用低家族子集拟合 $(K_{\mathrm{shared}}, A, \alpha)$ 并冻结参数，盲测更高家族语料（$M' \gg M$）的饱和容量 $P_{\mathrm{sat}}(M')$；（ii）跨供给盲测，固定同一语料由配置 $A$ 确定 $\widehat{K}_{\mathrm{reuse}}$，仅凭随机池测定的 $c_B$ 零参数预测异构配置 $B$ 的 $\widehat{P}_{\mathrm{sat}, B} = \widehat{K}_{\mathrm{reuse}} / c_B$ 并检验式 (4c)；（iii）配对打乱对照，在相同模态曝光率与计算量下对比真实配对与跨样本打乱配对，区分外部结构的真实对应增益与普通正则化作用。

---

## 五、学习动力学与训练策略

### 1. 训练阶段与过拟合
自然语料中，共享规律在全部 $N$ 条样本上同向叠加，家族约束在同源簇内叠加，个体细节只在单样本重复出现时孤立存在。梯度信噪比差异使训练依次经历三个阶段：（i）共享规律学习阶段（$0 < E \le E_{\mathrm{gen}}$，$\Delta h_{\mathrm{shared}}^{\mathrm{cal}}$ 快速上升，$\Delta h_{\mathrm{individual}} \approx 0$）；（ii）家族约束学习阶段（$\Delta h_{\mathrm{family}}$ 持续增长且 $\Delta_{\mathrm{cal}} \le \Delta_{\mathrm{cal}}^*$）；（iii）个体记忆主导阶段（$\eta > 1$ 且 $\Delta_{\mathrm{cal}} > \Delta_{\mathrm{cal}}^*$）。由此区分两类泛化失效机制：
- 个体记忆过拟合（过容拟合 $K_{\mathrm{individual}}$）：参数有效供给超过可复用需求（$\eta > 1$）且样本反复曝光时，模型记忆单条训练序列细节，引起末层 logit 范数膨胀（$\Delta_{\mathrm{cal}}$ 超出阈值）、中层三维几何被破坏，并使自由生成退化为训练序列复现。
- 低多样性偏置（家族数 $M$ 过少）：语料覆盖的超家族数 $M$ 过少时，即使个体记忆接近零（$\Delta h_{\mathrm{individual}} \approx 0, \Delta_{\mathrm{cal}} \approx 0$），模型也会把少数家族的局部统计当作全局规律，对陌生折叠造成负迁移。序列去重与宽窗口目标只能抑制 $K_{\mathrm{individual}}$，不能弥补家族多样性 $M$ 的不足。

### 2. 跨规模泛化衰减
不同规模模型记住个体细节的速度不同，以训练轮数 $E$ 或参数量 $P$ 为横轴无法对齐泛化退化的起点。在同一语料、相同训练目标与标准稠密主干下，当各规模模型学满基础共享规律并进入过容记忆阶段后，改以个体记忆 $\Delta h_{\mathrm{individual}}$ 为横轴，不同规模模型的陌生折叠增益 $\Delta h_{\mathrm{shared}}^{\mathrm{cal}}$ 会落在同一条单调下降曲线上；采用宽窗口目标与跨层解耦结构（如 `AttnRes` 与训练期几何辅助头）可抑制个体记忆与顶层梯度干扰，使模型保持在低校准误差的高泛化区间。

### 3. 终止条件与损失切换
- 双时间尺度与终止条件：在不同语料词元量 $D$ 与批大小 $B$ 下，可复用规律 $\Delta h_{\mathrm{reuse}}$ 主要由梯度更新步数 $t = ED/B$ 驱动，而个体细节 $\Delta h_{\mathrm{individual}}$ 主要由过剩容量 $(\eta - 1)_+$ 条件下的样本重复轮数 $E$ 驱动。由于两者随 $D$ 变化的比例不同，小语料的达峰轮数不能直接搬到大语料；大规模多轮训练应在恒定学习率平台期监测留出集可复用增益的边际斜率（$d\Delta h_{\mathrm{shared}}^{\mathrm{cal}}/dE,\, d\Delta h_{\mathrm{family}}/dE$）与 $\Delta_{\mathrm{cal}} \le \Delta_{\mathrm{cal}}^*$，待边际斜率趋平后再执行学习率退火。
- 训练中途损失切换：（i）中途切换序列主目标（$\mathcal{O}_1 \to \mathcal{O}_2$）会使总容量上限从 $c_{\infty}(\mathcal{O}_1)P$ 变为 $c_{\infty}(\mathcal{O}_2)P$，向低 $c_{\infty}$ 目标切换会清除超出新上限的细粒度记忆并获得新目标校准，保持相近 $c_{\infty}$ 则可保留已学知识；（ii）引入几何或物理辅助损失应从起点联合训练，或先冻结主干预热新预测头再逐步调高损失权重，避免随机初始化预测头向已收敛隐层引入高方差梯度。

### 4. 小规模策略外推
小规模实验测得的训练策略或下游中段续训方案能够外推至大规模模型，需满足两项无量纲对齐条件：
1. 相同供需区间对齐（Iso-$\eta$）：小规模实验与大规模任务须处于同一供需区间（$\mathrm{sign}(\eta_{\mathrm{pilot}} - 1) = \mathrm{sign}(\eta_{\mathrm{target}} - 1)$，常规预训练与中段续训统一控制于 $\eta \le 1, \Delta_{\mathrm{cal}} \approx 0$ 且具备足够家族覆盖），防止小语料过容区的正则化收益在大语料足容或欠容区反号。
2. 相同学习率相位对齐（Iso-Phase）：目标切换或中段续训的切入点须对齐学习率调度的相对相位 $\phi \in [0, 1]$（如恒定学习率平台后段），而非固定步数或轮数。

---

## 六、实证结果与通用推广

### 1. 目标标定常数
在单残基词表（$V = 20$）标准 Transformer 主干、数据充分区间（`0.5M–150M` 参数）测得的基准常数：

| 训练目标 | 似然评测协议 | 峰值 / 渐近单参容量 $c_{\infty}$ (`bits/param`) | 受控中位泛化窗口 $W$ | 掩码率校准特征 |
| :--- | :---: | :---: | :---: | :--- |
| `AR` | 精确链式自回归似然 | `3.45 / 2.98` | `6.3` | 仅单向前缀校准 |
| `MLM-15%` | 15% 掩码条件伪似然 | `0.75 / 0.70` | `23.5` | 低掩码表征校准，高掩码采样失准 |
| `MLM-30% / 50%` | 同掩码率条件伪似然 | `0.49 / 0.47`；`0.28 / 0.27` | — | 仅在对应训练掩码率附近局域校准 |
| `MDM`（均匀掩码） | 16 层掩码率顺序平均似然 | `0.27 / 0.27` | `137.7` | `(0, 1]` 全区间掩码率校准 |

### 2. 主要实证结果

| 理论命题 | 实测结果 |
| :--- | :--- |
| 单参容量稳健性与扩容反转 | 数据充分随机池内，跨越 `FP32/BF16`（`+0.015`）、权重衰减（`-0.008`）与 `Muon` 优化器（`0.97–1.04×`），$c_{\infty}$ 保持稳定；近 `22` 倍的泛化窗口差异（`6.3` vs `137.7`）使 `35M` 模型 `4×` MoE 扩容在 `MLM-15%` 下提升突变预测（`0.1207 → 0.1402`），而在 `AR` 下引发严重失校准并导致性能下降（`0.0896 → 0.0618`，$\Delta_{\mathrm{cal}}: 0.233 \to 8.070$） |
| 输入表示与连续几何收益 | 等总参数下，子词或三肽大词表占用 `20.0%–35.9%` 总参并降低远缘泛化；推理期连续三维结构输入比离散结构码本多获得 `+0.328 bits/res` 增益，训练期 `50%` 模态随机丢弃将坐标捷径失校准降低 `5.7×` |
| 个体记忆对齐与校准阈值 $\Delta_{\mathrm{cal}}^* = 0.25$ | 以 $\Delta h_{\mathrm{individual}}$ 为横轴可解释跨规模 `AR` 模型 `94.8%` 的陌生折叠增益方差（合成数据 $R^2 = 0.974\text{–}0.985$）；越过 $\Delta_{\mathrm{cal}} > 0.25\;\mathrm{bits/res}$ 伴随末层埋藏度探针 $R^2$ 下降 `40%–53%`（$\rho = -0.871$）及高相似度生成复现，而 $\Delta_{\mathrm{cal}} \le 0.25$ 区间低温生成训练集复现率为 `0.0%` |
| 开源模型预测节省量与亚线性家族需求 | `76` 个开源蛋白模型在 UniRef50（`17.28B` 残基）上的累计预测节省量 $B_{\mathrm{corpus}}$ 在 `27.1–29.1 Gbit` 趋于平台（单参节省由 `8M` 的 `1,425` 降至 `15B` 的 `1.79 bits/param`）；陌生折叠增益在 `650M` 后趋平，更大规模边际收益主要来自亚线性家族项 $K_{\mathrm{family}}(M) \propto M^{\alpha}$（实测 $\hat{\alpha} = 0.775$） |
| 先验定容与 4 组同预算经验缩放律对比 | 在 `1.05B` 零泄漏语料、`14` 轮（`14.68B` 词元）同预算对比中，因果律 `155M → 420M AR` 扩容后个体记忆上升（`0.261 → 0.469`）且陌生折叠泛化倒退（$\Delta h_{\mathrm{shared}}^{\mathrm{cal}}: 0.2845 \to 0.2649$，MegaScale `0.167 → 0.095`）；`182M MLM` 明显欠容；等激活计算量 `1.74B` 稠密 `MLM-15%` 在序列似然与 ProteinGym-217（`0.302` vs `0.306`）上与 `2.93B`（`978M` 核心）InfoSD 模型持平，但在未见折叠 MegaScale 探针（`0.416` vs `0.517`）、Domainome 探针（`0.337` vs `0.405`）、末层埋藏度（`0.342` vs `0.498`）及长程接触（AUROC `0.528` vs `0.627`）上均较低 |

### 3. 通用基础模型推广
脱离蛋白质序列与三维结构载体，信息供需方程 (1) 与参数定容关系 (4a)–(4c) 同样适用于一般基础模型：检索增强与长上下文条件输入对应增大外部条件供给 $B_{\mathrm{ext}}$ 以替代静态参数记忆；语料去重与清洗对应在保留领域多样性 $M$ 的前提下减少个体细节 $K_{\mathrm{individual}}$；窄域微调遗忘对应有限容量 $c P$ 向局部家族簇 $K_{\mathrm{family}}$ 的重新分配；权重共享循环深度与推理期扩展计算对应在不增加噪声记忆上限 $c_{\infty}P$ 的前提下提高复杂规律 $K_{\mathrm{reuse}}$ 的提取效率；而稀疏专家与外部键值存储则对应在固定激活计算量下按亚线性规律 $O(M^{\alpha})$ 扩展总知识容量。

---

## 参考文献

1. Shannon, C. E. A mathematical theory of communication. *Bell Syst. Tech. J.* **27**, 379–423 (1948).
2. Kolmogorov, A. N. Three approaches to the quantitative definition of information. *Probl. Inf. Transm.* **1**, 1–7 (1965).
3. Rissanen, J. Modeling by shortest data description. *Automatica* **14**, 465–471 (1978).
4. Dawid, A. P. Present position and potential developments: some personal views, statistical theory, the prequential approach. *J. R. Stat. Soc. A* **147**, 278–292 (1984).
5. Blier, L. & Ollivier, Y. The description length of deep learning models. *NeurIPS* **31**, 2216–2226 (2018).
6. Bialek, W., Nemenman, I. & Tishby, N. Predictability, complexity, and learning. *Neural Comput.* **13**, 2409–2463 (2001).
7. Delétang, G. et al. Language modeling is compression. *ICLR* (2024).
8. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. On calibration of modern neural networks. *ICML* (2017).
9. Hoffmann, J. et al. Training compute-optimal large language models. *NeurIPS* **35**, 30016–30030 (2022).
10. Muennighoff, N. et al. Scaling data-constrained language models. *NeurIPS* **36**, 50358–50376 (2023).
11. Cheng, X. et al. Training compute-optimal protein language models. *NeurIPS* **37** (2024).
12. Allen-Zhu, Z. & Li, Y. Physics of language models: Part 3.3, knowledge capacity scaling laws. *ICLR* (2025).
13. Morris, J. X. et al. How much do language models memorize? *arXiv:2505.24832* (2025).
14. Laine, E., Karami, Y. & Carbone, A. GEMME: a fast and simple global epistatic model predicting mutational effects. *Mol. Biol. Evol.* **36**, 2604–2619 (2019).
15. Dauparas, J. et al. Robust deep learning–based protein sequence design using ProteinMPNN. *Science* **378**, 49–56 (2022).
16. Su, J. et al. SaProt: protein language modeling with structure-aware vocabulary. *ICLR* (2024).
17. Wang, X. et al. Diffusion language models are versatile protein learners (DPLM). *ICML* (2024).
18. Hayes, T. et al. Simulating 500 million years of evolution with a language model (ESM3). *Science* **387**, 850–858 (2025).
19. Abramson, J. et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature* **630**, 493–500 (2024).
