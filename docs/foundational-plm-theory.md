# 蛋白质基础模型的信息供需平衡理论

蛋白质基础模型的参数定容、数据去重、目标选型、多模态融合、架构设计与训练动力学，统一受模型侧信息供给与数据侧信息需求在比特尺度上的平衡支配。直观推导见 [information-supply-demand-primer.md](information-supply-demand-primer.md)，完整实验证据见 [manuscript-cn.md](manuscript-cn.md)。

---

## 一、基本公设、供需母式与度量体系

### 1. 问题设定与供需母式
经典香农信源编码假定真实分布已知，仅度量给定规则下单条序列的条件残差熵率；基础模型面对未知分布，须从包含 $N$ 条样本、覆盖 $M$ 个独立结构超家族（总词元数 $D$）的数据集中同时习得共享规则并压缩样本。融合香农信源编码、柯尔莫哥洛夫算法复杂度、两段式最小描述长度（MDL）与层次互信息理论，数据集的无损描述总长拆解为共享规则词典体积与个体条件残差之和，并与模型侧信息供给在全局比特（$\mathrm{bits}$）尺度上建立平衡：

$$
\underbrace{c_{\infty}\, P}_{\text{参数容量供给}} \;+\; \underbrace{B_{\mathrm{ext}}}_{\text{外部条件供给}} \;\;\longleftrightarrow\;\; \underbrace{K_{\mathrm{univ}}}_{\text{普适规律 } O(1)} \;+\; \underbrace{K_{\mathrm{spec}}}_{\text{家族约束 } O(M^{\alpha})} \;+\; \underbrace{K_{\mathrm{res}}}_{\text{个体残差 } O(N)} \tag{1}
$$

右侧表示数据的客观信息需求：$K_{\mathrm{univ}}$ 为全库仅存一份的跨折叠通用物理与立体化学规律，$K_{\mathrm{spec}}$ 为跨同源样本共享的超家族特异演化约束（两者合称去冗余有效规律 $K_{\mathrm{useful}} = K_{\mathrm{univ}} + K_{\mathrm{spec}}$），$K_{\mathrm{res}}$ 为给定全部共享规律后逐样本累加的个体随机残差。左侧表示模型的信息供给：$P$ 为架构无关的模型总参数量（统括嵌入层、主干权重与稀疏查表或专家参数；分析浮点算力效率时单独附注激活参数 $P_{\mathrm{active}}$），$c_{\infty}$ 为给定架构与训练目标下的单总参渐近物理存储上限（$\mathrm{bits/param}$），$B_{\mathrm{ext}}$ 为推理期外部输入条件替模型参数卸载的规则体积。

### 2. 双层度量体系与桥接禁令
理论分析与实验测量严格区分以下两个度量层级：

| 度量层级 | 单位与理论基准 | 核心符号 | 物理含义 | 测定方法 |
| :--- | :--- | :--- | :--- | :--- |
| 全库去冗余层（定容层） | 全局 $\mathrm{bits}$（两段式 MDL / 层次互信息） | $K_{\mathrm{univ}}, K_{\mathrm{spec}}, K_{\mathrm{res}}$；$c_{\infty}P, B_{\mathrm{ext}}$ | 共享规则词典的去重比特体积与参数物理存储上限 | 纯随机池饱和标定 $c_{\infty}$；嵌套自然子集饱和外推 $K_{\mathrm{useful}}$ |
| 单序列熵率层（观测层） | 每残基 $\mathrm{bits/res}$（香农条件交叉熵） | $H_0, H, \Delta_{\mathrm{cal}}$；$\Delta h_{\mathrm{univ}}, \Delta h_{\mathrm{spec}}, \Delta h_{\mathrm{res}}, b_{\mathrm{ext}}$ | 固定模型对单条序列的预测交叉熵、相对均匀先验 $H_0$ 的熵降与条件互信息 | 三层留出集前向似然评测、凸温度缩放与外部条件对照 |

将单残基校准熵降在全库总词元数 $D$ 上直接求和所得的语料累计节省比特（$D \cdot \Delta h$），反映同一套规则 $K_{\mathrm{useful}}$ 在海量同源样本上重复兑现省下的表面编码流量；因其包含同源样本复用倍数，数值远大于规则本身的去重体积，除以 $P$ 所得的样本复用比不可混作单参物理容量 $c_{\infty}$ 或代入参数定容。

---

## 二、信息需求：层次分解、留出观测与过拟合分类

### 1. 三层需求尺度与多模态链式法则

| 信息成分 | 规模阶数 | 生物学与物理内涵 | 增长特征 |
| :--- | :---: | :--- | :--- |
| 普适规律 $K_{\mathrm{univ}}$ | $O(1)$ | 跨折叠通用的序列统计语法、立体化学与折叠热力学 | 跨语料常数，极早饱和 |
| 家族约束 $K_{\mathrm{spec}}$ | $O(M^{\alpha})$（$0<\alpha<1$） | 超家族位点保守谱、共进化耦合与特异功能约束 | 因跨家族复用局部结构基序呈亚线性增长 |
| 个体残差 $K_{\mathrm{res}}$ | $O(N)$ | 给定共享规律后的中性漂变与未观测环境自由度 | 随样本数线性扩张，无跨样本迁移价值 |

有效规律与个体残差的边界取决于观测条件：单序列下因缺少结构、同源或环境上下文而表现为 $K_{\mathrm{res}}$ 的表观变异，补齐条件后即转化为可预测的条件规律。多模态遵循链式法则正交扩展：任一模态作为推理输入时，在单序列层提供条件互信息 $b_{\mathrm{ext}}$ 并在全库层卸载存储负担 $B_{\mathrm{ext}}$；作为联合输出时则扩展有效需求 $K_{\mathrm{useful}}$ 以吸收富余容量，但若将高熵离散结构码本与氨基酸共词表联合输出，结构轨道将挤占主导参数份额并稀释序列建模容量。

### 2. 三层留出恒等式与凸温度校准
在未见折叠、同家族未见同源与训练集三层嵌套集合上，相对词表大小 $V$ 的均匀先验 $H_0 = \log_2 V$（标准单残基词表 $V = 20$，$H_0 = 4.322\;\mathrm{bits/res}$），每残基预测熵降满足恒等分解：

$$
\underbrace{\big(H_0 - H_{\mathrm{unseen\_fold}}\big)}_{\Delta h_{\mathrm{univ}}} \;+\; \underbrace{\big(H_{\mathrm{unseen\_fold}} - H_{\mathrm{unseen\_homolog}}\big)}_{\Delta h_{\mathrm{spec}}} \;+\; \underbrace{\big(H_{\mathrm{unseen\_homolog}} - H_{\mathrm{train}}\big)}_{\Delta h_{\mathrm{res}}} \;=\; H_0 - H_{\mathrm{train}} \tag{2a}
$$

通过严格凸标量温度缩放，留出集交叉熵唯一分离为内在校准交叉熵与非负校准误差：

$$
H_{\mathrm{unseen\_fold}} \;=\; \underbrace{\min_{T > 0} H_{\mathrm{unseen\_fold}}(T)}_{H_{\mathrm{unseen\_fold}}^{\mathrm{cal}}} \;+\; \Delta_{\mathrm{cal}}, \qquad \Delta_{\mathrm{cal}} \ge 0 \tag{2b}
$$

### 3. 两类正交过拟合机制
- 个体残差过拟合（吞噬 $K_{\mathrm{res}}$）：当模型参数容量超过净有效需求时，顶层为硬记个体噪声产生 logit 范数膨胀（$\Delta_{\mathrm{cal}}$ 越界），在保留局域统计特征的同时自顶向下擦除中间层习得的非局域三维几何，并使自由生成退化为训练样本抄袭。
- 窄域家族偏置（小 $M$ 过拟合）：当训练语料覆盖的独立超家族数 $M$ 过少时，即便个体残差为零（$\Delta h_{\mathrm{res}} = 0$），模型亦会将少数家族的局部统计误判为普适物理规律而产生跨折叠负迁移。序列去重与宽窗口目标仅抑制 $K_{\mathrm{res}}$，不可替代家族多样性 $M$。

---

## 三、信息供给：物理容量、训练动力学与架构分工

### 1. 单参渐近容量与受控泛化窗口
在不可压缩的冻结均匀随机序列池（$K_{\mathrm{useful}} = 0$，真实熵率 $H_0 = \log_2 V$）上，训练集交叉熵低于 $H_0$ 的每一比特均物理存储于总参数 $P$ 中。记等效训练轮数 $E$ 为累计训练词元数与语料总词元数 $D$ 之比，定义单总参渐近容量上限 $c_{\infty}$，并在固定受控测试台上将纯随机池显著记忆起飞轮数 $E_{\mathrm{mem}}$（达到 `5%` 容量上限）与结构化语料共享规律收敛轮数 $E_{\mathrm{gen}}$ 之比定义为受控泛化窗口 $W$：

$$
c_{\infty} \;=\; \lim_{E \to \infty} \frac{D\,\big[H_0 - H_{\mathrm{train}}(E)\big]_+}{P}, \qquad W \;=\; \frac{E_{\mathrm{mem}}}{E_{\mathrm{gen}}} \tag{3}
$$

- 渐近容量不变律：$c_{\infty}$ 仅由模型架构与训练目标决定，对参数与语料规模 $(P, D)$、数值精度、权重衰减及谱正交优化器（`Muon`）严格不变，可由小模型纯随机标定直接迁移至全量定容。
- 窗口适用边界：$E_{\mathrm{mem}}$ 受批大小调度、优化器谱拉平效应及自然序列保守基序索引加速而发生平移；因此 $W$ 仅作固定测试台上的跨目标范式横向比较标尺，不用于跨语料外推绝对早停轮数。
- 目标谱系权衡：单向自回归（`AR`）按确定性前缀寻址，$c_{\infty}$ 最高但窗口 $W$ 最窄且缺失双向共进化上下文；部分掩码（`MLM`）至全区间均匀掩码扩散（`MDM`）随掩码组合随机性升高，$c_{\infty}$ 单调递减而泛化窗口 $W$ 显著扩张，其中均匀 `MDM` 独具全掩码率从头生成校准，低至中等掩码目标则兼顾高单参存储效率与双向表征安全窗口。

### 2. 信噪比动力学与单曲线擦除律
在结构化语料上，普适规律在全库 $N$ 条样本同向叠加、家族约束在同源簇内叠加、个体残差仅单样本孤立出现。三者悬殊的梯度信噪比驱动训练依次经历三个阶段：
1. 普适规律快充期（$0 < E \le E_{\mathrm{gen}}$）：跨折叠通用规律率先收敛，$\Delta h_{\mathrm{univ}}^{\mathrm{cal}}$ 快速上升而残差吸收近零（$\Delta_{\mathrm{cal}} \approx 0$）。
2. 家族约束沉淀期（$E > E_{\mathrm{gen}}$ 且 $\Delta_{\mathrm{cal}}(E) \le \Delta_{\mathrm{cal}}^*$）：模型持续写入超家族共进化约束 $\Delta h_{\mathrm{spec}}$ 直至有效规律或容量饱和，宽窗口目标天然驻留于该校准区。
3. 残差接管与几何擦除期（过容窄窗口越过 $\Delta_{\mathrm{cal}}(E) > \Delta_{\mathrm{cal}}^*$）：过剩容量持续吞噬 $K_{\mathrm{res}}$，顶层高范数残差记忆捷径自顶向下覆盖中间层非局域三维几何。将训练横轴由轮数 $E$ 转换为在线已吸收残差 $\Delta h_{\mathrm{res}}$ 后，跨不同 $(P, D)$ 规模的校准泛化衰减严格坍缩至同一条尺度不变曲线，并由在线留出校准误差 $\Delta_{\mathrm{cal}}$ 统一监测。

### 3. 表示接口守恒与架构三轴分工
表示接口遵循三条信息守恒准则：（i）固定总参数量 $P$ 下，单残基词表（$V = 20$）避免静态子词或多肽嵌入表侵占主干计算参数并保持残基级几何对齐；（ii）由数据处理不等式，连续刚体不变相对几何读取优于离散结构码本量化，配合训练期模态随机丢弃与坐标热抖动可阻断静态坐标指纹捷径；（iii）训练期挂载轻量连续几何辅助头可将末层逐残基梯度秩拓宽至单点词表单纯形（秩 $V - 1 = 19$）之外，抑制顶层表示坍缩而不挤占推理序列容量。

在此接口上，主干架构机制沿三个正交维度分工：

| 架构维度 | 代表机制 | 对总参 $P$ 与 $c_{\infty}$ 的作用 | 供需功能定位 |
| :--- | :--- | :--- | :--- |
| 计算深度复用 | 中层权重共享循环（`Looped`） | 保持 $P$ 与 $c_{\infty}$ 不变，增加激活计算步数 | 在参数受限或高阶耦合场景深化有效规律提取，不扩增噪声存储上限 |
| 深度选择性路由 | 深度注意力残差与多流路由（`AttnRes` / `mHC`，`FP32` 归约） | 轻微抬升有效主干利用率 | 隔离浅中层非局域三维几何与顶层词元读出，阻断自顶向下几何擦除 |
| 稀疏参数扩展 | 稀疏专家路由（`MoE`）与局部 `k-mer` 查表（`Engram`） | 恒定激活算力 $P_{\mathrm{active}}$ 下扩展总参 $P$ | 在宽窗口与高异质性大语料（高 $M$，$\eta \le 1$）下高效扩充家族与微环境存储容量 |

---

## 四、供需相图、先验定容与标准化研发流程

### 1. 供需比、先验定容方程与在线校准护栏
定义无量纲信息供需比 $\eta$ 为参数物理存储上限与净有效规律需求之比；令 $\eta = 1$ 给出宽窗口饱和训练下的最小足容总参数规模 $P^*$，并以未见折叠留出集上的普适温度校准阈值 $\Delta_{\mathrm{cal}}^*$ 界定无擦除安全运行区：

$$
\eta \;=\; \frac{c_{\infty}\, P}{\big[\,K_{\mathrm{useful}} - B_{\mathrm{ext}}\,\big]_+}, \qquad P^* \;=\; \frac{\big[\,K_{\mathrm{useful}} - B_{\mathrm{ext}}\,\big]_+}{c_{\infty}}, \qquad \Delta_{\mathrm{cal}}(E) \;\le\; \Delta_{\mathrm{cal}}^* \tag{4}
$$

传统仅按算力幂律分配参数与词元的经验缩放律（$P \propto C^{a}$）忽略了目标依赖的单参容量 $c_{\infty}$、外部供给卸载 $B_{\mathrm{ext}}$ 以及超家族亚线性饱和 $K_{\mathrm{spec}}(M) \propto M^{\alpha}$，因而在低容量目标上系统性欠容（$\eta \ll 1$）、在多轮高容量窄窗口目标上过容擦除（$\eta > 1$），或将稠密推理算力与稀疏记忆容量混为一谈。式 (4) 则直接依据跨尺度不变常数 $c_{\infty}$ 与实测净需求锁定参数规模。

### 2. 标准化三阶段研发流程（Step 1–3）
利用 $c_{\infty}$ 与 $\Delta_{\mathrm{cal}}^*$ 的跨尺度不变性，仅用不足全量预训练 `1%` 的先导算力即可完成架构择优与全库一次定容：
1. Step 1（小尺度受控标定与架构初筛）：在相同小参数预算下，将候选架构与同条件复现的主流基线置于冻结纯随机池标定 $c_{\infty}$，并在受控真值合成池上对比受控泛化窗口 $W$、有效熵降 $(\Delta h_{\mathrm{univ}}^{\mathrm{cal}}, \Delta h_{\mathrm{spec}})$、深层几何保持率与 $\Delta_{\mathrm{cal}}$，筛除未达标设计。
2. Step 2（嵌套自然子集饱和与需求外推）：在针对下游测试集严格去污染的嵌套自然蛋白子集（$M_1 < M_2 < M_3$）上将晋级架构与复现基线训练至足容校准饱和（$\eta \ge 1, \Delta_{\mathrm{cal}} \approx 0$），在真实蛋白上锁定唯一优胜架构，同时由三层留出拆解分离常数 $K_{\mathrm{univ}}$ 并拟合幂律 $K_{\mathrm{spec}}(M) \propto M^{\alpha}$ 外推目标全库需求 $K_{\mathrm{useful}}$。
3. Step 3（全库一步定容与在线护栏收官）：按式 (4) 计算目标参数规模 $P^*$ 单次开训，全程在留出集上联合监控有效熵降边际斜率 $(d\Delta h_{\mathrm{univ}}^{\mathrm{cal}}/dE,\, d\Delta h_{\mathrm{spec}}/dE)$ 与在线校准护栏 $\Delta_{\mathrm{cal}}(E) \le \Delta_{\mathrm{cal}}^*$。

### 3. 动态损失切换与跨尺度策略外推准则
- 双时钟解耦律：跨不同语料规模 $D$ 与批大小 $B$，共享规律 $\Delta h_{\mathrm{useful}}$ 的写入由梯度更新步数 $t = ED/B$ 驱动，而个体残差 $\Delta h_{\mathrm{res}}$ 的写入由过剩容量 $(\eta - 1)_+$ 门控下的样本重复轮数 $E$ 驱动且受保守基序非线性加速。因两套时钟缩放比例不同，小规模实验的绝对达峰轮数 $E_{\mathrm{peak}}$ 不可闭式外推至全量训练，全量收官须以在线 $\Delta h_{\mathrm{res}}(E)$、$\Delta_{\mathrm{cal}}(E)$ 与留出集边际熵降斜率为准。
- 中途变损两定律：（i）训练中途切换序列主目标（$\mathcal{O}_1 \to \mathcal{O}_2$）使稳态参数容量上限发生阶跃 $c_{\infty}(\mathcal{O}_1)P \to c_{\infty}(\mathcal{O}_2)P$；下调 $c_{\infty}$ 会冲刷超出新上限的精细耦合以换取新目标校准，上调或保持高 $c_{\infty}$ 则在 $\Delta_{\mathrm{cal}} \le \Delta_{\mathrm{cal}}^*$ 预算内维持高装载效率。（ii）中途接入正交物理或几何辅助损失（$+\lambda(t)\mathcal{L}_{\mathrm{aux}}$）在稳态下扩展有效需求并拓宽梯度秩，但须自 $t = 0$ 联训，或先执行冻结主干的新头预热再配合权重平滑爬坡，防止随机初始化新头向已收敛隐层倒灌高范数噪声梯度。
- 跨尺度策略外推双准则：小规模先导实验测得的训练策略或特化续训优劣排序可严格外推至全量任务，当且仅当满足两条无量纲对齐条件：（i）等相区对齐（Iso-$\eta$），先导实验与全量任务同处相同供需相区（$\mathrm{sign}(\eta_{\mathrm{pilot}} - 1) = \mathrm{sign}(\eta_{\mathrm{target}} - 1)$，常规预训练与续训统一对齐于 $\eta \le 1, \Delta_{\mathrm{cal}} \approx 0$ 且 $M \ge M_{\min}$），防止小池过容区的洗噪伪红利在大语料欠容/足容区反号；（ii）等相位对齐（Iso-Phase），目标切换或续训分叉节点统一锚定学习率调度的相对相位 $\phi \in [0, 1]$（如 WSD 稳态期后段分叉点），而非固定步数或轮数。

---

## 五、核心标定常数与实证锚点

以下汇总跨尺度不变的基准标定常数与关键相变实证锚点（实验配置与完整模型评测表见 [manuscript-cn.md](manuscript-cn.md)）：

### 1. 基础序列目标的物理容量与窗口常数
在单残基词表（$V = 20$）标准 Transformer 主干上跨越 `0.5M–150M` 总参数标定的基准常数：

| 训练目标 | 似然读出口径 | 峰值 / 渐近单参容量 $c_{\infty}$ (`bits/param`) | 受控中位泛化窗口 $W$ | 掩码率校准特性 |
| :--- | :---: | :---: | :---: | :--- |
| `AR` | 精确链式联合似然 | `3.45 / 2.98` | `6.3` | 仅单向前缀校准 |
| `MLM-15%` | 15% 掩码条件伪似然 | `0.75 / 0.70` | `23.5` | 低掩码表征校准，高掩码生成失准 |
| `MLM-30% / 50%` | 同掩码率条件伪似然 | `0.49 / 0.47`；`0.28 / 0.27` | — | 仅在对应固定掩码率附近局域校准 |
| `MDM`（均匀掩码） | 全区间顺序平均似然 | `0.27 / 0.27` | `137.7` | `(0, 1]` 全掩码率 `98.5%` 校准 |

### 2. 理论关键判据的实证锚点

| 理论命题 | 核心实证定量锚点 |
| :--- | :--- |
| $c_{\infty}$ 跨尺度与优化不变性 | 跨越 `300×` 参数规模（`0.5M–150M`）、数值精度（`FP32/BF16` 偏差 `+0.015`）、权重衰减（`-0.008`）与 `Muon` 谱正交优化（`0.97–1.04×`），渐近容量严格守恒 |
| 接口与连续多模态增益 | 等总参下扩充子词/三肽词表侵占 `20.0%–35.9%` 总参并拉低 $c_{\infty}$ 与自然泛化；三维骨架提供 $b_{\mathrm{ext}} \approx 0.71\text{–}0.98\;\mathrm{bits/res}$，连续几何读取较离散码本多挽回 `+0.20–0.33 bits/res`，`50%` 条件随机丢弃压低坐标捷径失校准 `5.7×` |
| 普适校准护栏 $\Delta_{\mathrm{cal}}^* = 0.25\;\mathrm{bits/res}$ | 跨合成相图与自然多尺度轨迹，$\Delta h_{\mathrm{univ}}^{\mathrm{cal}}$ 随 $\Delta h_{\mathrm{res}}$ 单曲线坍缩（$R^2 = 0.948\text{–}0.985$）；越过 $\Delta_{\mathrm{cal}} > 0.25\;\mathrm{bits/res}$ 统一触发末层埋藏度几何擦除（跌落 `40%–53%`，$\rho = -0.871$）、未见折叠稳定性坍缩与 `59.4%–76.6%` 训练集生成抄袭（校准态抄袭率为 `0.0%`） |
| 开源全库缩放饱和上限 | 全量 UniRef50 上开源模型参数每扩 `10×` 语料累计节省仅增 `3.2–6.1 Gbit` 并于 `27.1–29.1 Gbit` 触顶；$\Delta h_{\mathrm{univ}}^{\mathrm{cal}}$ 早熟饱和，大规模边际参数主要追逐亚线性家族尾项 $\Delta h_{\mathrm{spec}}(M) \propto M^{\alpha}$（实测 $\hat{\alpha} \approx 0.78$） |
| 先验定容对比传统经验缩放律 | 在零泄露自然语料同算力受控对比中，按式 (4) 先验定容的模型全程保持 $\Delta_{\mathrm{cal}} < 10^{-4}\;\mathrm{bits/res}$ 与零几何擦除，在未见折叠熵降、折叠稳定性、功能预测与长程接触上全面超越同预算经验 MLM / CLM 缩放律及大规模开源基线 |

---

## 六、向通用基础模型的推广

剥离蛋白质序列与三维结构载体，供需母式 (1) 与定容护栏 (4) 给出了通用基础模型学习的统一信息账本：检索增强与长上下文注入对应抬升外部条件供给 $B_{\mathrm{ext}}$ 以卸载静态参数记忆；高质量去重与清洗对应在保留领域多样性 $M$ 的前提下削减个体噪声 $K_{\mathrm{res}}$；窄域微调遗忘对应固定容量 $c_{\infty}P$ 向局部 $K_{\mathrm{spec}}$ 的重分配；深度循环计算与推理期思维链扩展对应在不增加参数噪声存储上限 $c_{\infty}P$ 的前提下提高复杂规律 $K_{\mathrm{useful}}$ 的提取效率；而稀疏专家与外部记忆查表则对应在恒定激活算力下按 $O(M^{\alpha})$ 扩展世界知识总容量。

---

## 参考文献

1. Shannon, C. E. A mathematical theory of communication. *Bell Syst. Tech. J.* **27**, 379–423 (1948).
2. Kolmogorov, A. N. Three approaches to the quantitative definition of information. *Probl. Inf. Transm.* **1**, 1–7 (1965).
3. Rissanen, J. Modeling by shortest data description. *Automatica* **14**, 465–471 (1978).
4. Bialek, W., Nemenman, I. & Tishby, N. Predictability, complexity, and learning. *Neural Comput.* **13**, 2409–2463 (2001).
5. Delétang, G. et al. Language modeling is compression. *ICLR* (2024).
6. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. On calibration of modern neural networks. *ICML* (2017).
7. Hoffmann, J. et al. Training compute-optimal large language models. *NeurIPS* **35**, 30016–30030 (2022).
8. Muennighoff, N. et al. Scaling data-constrained language models. *NeurIPS* **36**, 50358–50376 (2023).
9. Allen-Zhu, Z. & Li, Y. Physics of language models: Part 3.3, knowledge capacity scaling laws. *ICLR* (2025).
10. Morris, J. X. et al. How much do language models memorize? *arXiv:2505.24832* (2025).
11. Laine, E., Karami, Y. & Carbone, A. GEMME: a fast and simple global epistatic model predicting mutational effects. *Mol. Biol. Evol.* **36**, 2604–2619 (2019).
12. Dauparas, J. et al. Robust deep learning–based protein sequence design using ProteinMPNN. *Science* **378**, 49–56 (2022).
13. Su, J. et al. SaProt: protein language modeling with structure-aware vocabulary. *ICLR* (2024).
14. Wang, X. et al. Diffusion language models are versatile protein learners (DPLM). *ICML* (2024).
15. Hayes, T. et al. Simulating 500 million years of evolution with a language model (ESM3). *Science* **387**, 850–858 (2025).
16. Abramson, J. et al. Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature* **630**, 493–500 (2024).
