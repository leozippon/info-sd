# 蛋白质基础模型的信息供需理论（InfoSD）

信息供需理论（InfoSD）在全局比特尺度上建立数据侧信息需求与模型侧有效信息供给的定量平衡，统一解释并预测基础模型的容量定容、目标选型、泛化退化、多模态条件化与架构分工。直观推导见 [information-supply-demand-primer.md](information-supply-demand-primer.md)，完整实验记录见 [manuscript-cn.md](manuscript-cn.md)。

---

## 一、基本公设、供需账本与双层度量

### 1. 进化复用与供需母式
经典香农信源编码假定真实分布已知，仅度量给定分布下单条序列的条件残差熵率；基础模型面对未知分布，须从包含 $N$ 条序列、覆盖 $M$ 个独立结构超家族（去重总词元数 $D$）的语料中同时习得共享规律并编码样本。结合香农信源编码、两段式与序贯最小描述长度（MDL）及层次互信息，语料的无损描述总需求 $K$ 与模型的可用信息供给 $\mathcal{S}$ 在全局比特（$\mathrm{bits}$）尺度上满足：

$$
\begin{gathered}
K \;=\; \underbrace{\overbrace{K_{\mathrm{shared}}}^{\text{跨折叠共享 } O(1)} \;+\; \overbrace{K_{\mathrm{family}}}^{\text{家族约束 } O(M^{\alpha})}}_{K_{\mathrm{reuse}}} \;+\; \underbrace{K_{\mathrm{individual}}}_{\text{个体细节 } O(N)}, \\
\mathcal{S} \;=\; \underbrace{c\, P}_{\text{参数有效供给}} \;+\; \underbrace{B_{\mathrm{ext}}}_{\text{外部条件供给}}
\end{gathered} \tag{1}
$$

需求侧将语料信息拆解为全库仅需表示一次的跨折叠共享规律 $K_{\mathrm{shared}}$、跨同源成员复用的超家族约束 $K_{\mathrm{family}}$（两者合称可复用信息需求 $K_{\mathrm{reuse}} = K_{\mathrm{shared}} + K_{\mathrm{family}}$），以及给定全部可复用规律后逐样本累加的个体序列细节 $K_{\mathrm{individual}}$。供给侧由参数习得容量与推理期外部证据共同构成：$P$ 为与供给标定口径一致的模型参数量（全总参口径统括嵌入层、主干与稀疏专家或查表参数；单独核算稠密主干或浮点算力时显式区分核心参数 $P_{\mathrm{core}}$ 与激活参数 $P_{\mathrm{active}}$），$c$ 为给定架构、训练目标与训练预算下的单参有效信息供给（$\mathrm{bits/param}$，充分训练渐近上限记为 $c_{\infty}$），$B_{\mathrm{ext}}$ 为推理期显式输入的外部证据所满足的规则比特数。

### 2. 双层度量体系与桥接禁令
理论推导与实验观测严格区分全局表示成本与单残基预测熵率两个层级：

| 度量层级        | 单位与信息论基准                          | 核心符号                                                                                                                                                                                                  | 物理含义                                      |
| :---------- | :-------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------- |
| 全局去冗余层（定容层） | $\mathrm{bits}$（MDL 描述长度 / 层次互信息） | $K_{\mathrm{shared}}, K_{\mathrm{family}}, K_{\mathrm{individual}}, K_{\mathrm{reuse}}, K$；$c, c_{\infty}, B_{\mathrm{ext}}, \mathcal{S}$                                                             | 去重规则所需的表示成本与模型参数的物理有效供给                   |
| 单序列熵率层（观测层） | $\mathrm{bits/res}$（香农条件交叉熵）      | $H_0, L_T, L_H, L_F, L_F^{\mathrm{cal}}, \Delta_{\mathrm{cal}}$；$\Delta h_{\mathrm{shared}}, \Delta h_{\mathrm{family}}, \Delta h_{\mathrm{reuse}}, \Delta h_{\mathrm{individual}}, b_{\mathrm{ext}}$ | 固定模型在三层群体上的平均交叉熵、相对均匀先验 $H_0$ 的预测增益与外部条件预测增益 |

将单残基预测增益在语料总词元数 $D$ 上求和所得的累计预测节省量 $B_{\mathrm{corpus}} = D \cdot \Delta h$，度量的是同一套规则 $K_{\mathrm{reuse}}$ 在大量同源序列上反复使用所兑现的总预测流量。由于包含同源复用倍数，$B_{\mathrm{corpus}}$ 可比规则本身的表示成本高出数个数量级；$B_{\mathrm{corpus}}/P$ 度量的是单参预测杠杆率，既不等于单参物理容量 $c$，亦不可直接将 $D \cdot \Delta h$ 代入定容方程充当 $K_{\mathrm{reuse}}$。

---

## 二、信息需求分解、留出观测与过拟合机制

### 1. 三层需求尺度与条件转化边界

| 需求成分 | 规模阶数 | 物理与进化内涵 | 增长与迁移特征 |
| :--- | :---: | :--- | :--- |
| 共享规律 $K_{\mathrm{shared}}$ | $O(1)$ | 跨折叠通用的氨基酸统计语法、立体化学与疏水折叠热力学 | 跨语料常数，小容量即可饱和并迁移至陌生折叠 |
| 家族约束 $K_{\mathrm{family}}$ | $O(M^{\alpha})$（$0<\alpha<1$） | 超家族位点保守谱、共进化耦合与催化或结合功能偏好 | 因不同折叠间复用局部结构基序而随家族数亚线性增长（$A M^{\alpha}$） |
| 个体细节 $K_{\mathrm{individual}}$ | $O(N)$ | 给定共享与家族规律后的中性漂变与单序列特异变异 | 随样本数线性增长，无跨样本迁移价值 |

可复用规律与个体细节的分界取决于推理条件：单序列输入下因缺少骨架几何、同源对齐或配体上下文而表现为 $K_{\mathrm{individual}}$ 的表观变异，在推理期补齐相应外部条件后即转化为可预测的条件规律（在观测层提供条件增益 $b_{\mathrm{ext}}$，在定容层卸载参数需求 $B_{\mathrm{ext}}$）。反之，若要求模型联合输出高熵附加模态（如将离散结构码本与氨基酸并入同一预测词表），则会扩张目标总需求并挤占序列建模容量。

### 2. 三层留出恒等式与凸温度校准
在严密去污染的训练集（$T$）、同家族未见同源（$H$）与未见折叠（$F$）三层群体上，记同一似然协议下的平均交叉熵分别为 $L_T, L_H, L_F$（$\mathrm{bits/res}$）。相对于词表大小为 $V$ 的均匀先验熵 $H_0 = \log_2 V$（单残基氨基酸词表 $V = 20$ 时 $H_0 \approx 4.3219\;\mathrm{bits/res}$），训练集总预测增益满足精确裂项恒等式：

$$
H_0 - L_T \;=\; \underbrace{\overbrace{\big(H_0 - L_F\big)}^{\Delta h_{\mathrm{shared}}} \;+\; \overbrace{\big(L_F - L_H\big)}^{\Delta h_{\mathrm{family}}}}_{\Delta h_{\mathrm{reuse}} \;=\; H_0 - L_H} \;+\; \underbrace{\big(L_H - L_T\big)}_{\Delta h_{\mathrm{individual}}} \tag{2a}
$$

其中 $\Delta h_{\mathrm{reuse}} = \Delta h_{\mathrm{shared}} + \Delta h_{\mathrm{family}} = H_0 - L_H$ 为可迁移至新同源序列的总可复用预测增益（向陌生折叠迁移时仅余 $\Delta h_{\mathrm{shared}}$）。由于有限样本留出差值满足相加恒等，式 (2a) 提供群体层面的无偏泛化分解；为进一步剥离输出层过自信（logit 范数膨胀）造成的表观交叉熵恶化，对未见折叠 logits 施加严格凸标量温度缩放，唯一分离出校准后交叉熵与非负校准惩罚：

$$
L_F(1) \;=\; \underbrace{\min_{T > 0} L_F(T)}_{L_F^{\mathrm{cal}}} \;+\; \Delta_{\mathrm{cal}}, \qquad \Delta_{\mathrm{cal}} \ge 0, \qquad \Delta h_{\mathrm{shared}}^{\mathrm{cal}} \;=\; H_0 - L_F^{\mathrm{cal}} \tag{2b}
$$

由于单独缩放输出层温度即可改变 $\Delta_{\mathrm{cal}}$ 而不改变隐层几何，似然排序、冻结表征线性探针与实际序列生成须分别独立核验，以区分“输出读出失准”与“内部表征几何擦除”。

### 3. 两类正交过拟合机制
1. 个体记忆接管（过容吞噬 $K_{\mathrm{individual}}$）：当有效容量供给超过语料可复用需求（$\eta > 1$）且持续重复曝光训练样本时，模型吸收单样本细节 $K_{\mathrm{individual}}$，引发末层 logit 范数膨胀（$\Delta_{\mathrm{cal}}$ 攀升），自顶向下覆盖中间层已习得的非局域三维几何，并导致低温或常温自由生成退化为训练序列复现。
2. 窄域家族偏置（低多样性 $M$ 偏置）：当训练语料覆盖的超家族数 $M$ 过小时，即便个体记忆近零（$\Delta h_{\mathrm{individual}} \approx 0, \Delta_{\mathrm{cal}} \approx 0$），模型仍会将少数家族的局部共进化特征误作普适规律，对陌生折叠产生负迁移。序列去重与宽窗口目标仅能抑制 $K_{\mathrm{individual}}$，不能替代家族覆盖度 $M$。

---

## 三、信息供给标定、训练动力学与架构分工

### 1. 单参有效供给与受控泛化窗口
在总熵满足 $D_{\mathrm{rand}} H_0 > c_{\infty} P$ 的不可压缩独立均匀随机序列池（$K_{\mathrm{reuse}} = 0$，真实熵率恒为 $H_0 = \log_2 V$）上，训练集交叉熵低于 $H_0$ 的每一比特均物理存储于参数 $P$ 中。记等效训练轮数 $E$ 为累计训练词元数与语料去重词元数之比，单参有效供给 $c(E)$、渐近容量上限 $c_{\infty}$ 与受控泛化窗口 $W$ 定义为：

$$
c(E) \;=\; \frac{D_{\mathrm{rand}}\,\big[H_0 - L_T(E)\big]_+}{P}, \qquad c_{\infty} \;=\; \lim_{E \to \infty} c(E), \qquad W \;=\; \frac{E_{\mathrm{mem}}}{E_{\mathrm{gen}}} \tag{3}
$$

其中 $E_{\mathrm{mem}}$ 为随机池上达到固定小比例（如 $5\%$）渐近记忆上限的特征起飞轮数，$E_{\mathrm{gen}}$ 为同架构在受控结构化语料上习得共享规律的特征收敛轮数。
- 可饱和区容量平台：由于 $L_T \ge 0$ 恒限制 $c(E) \le D_{\mathrm{rand}} H_0 / P$，$c_{\infty}$ 并非脱离数据规模的绝对物理常数；但在数据充分的可饱和区（$D_{\mathrm{rand}} H_0 \gg c_{\infty} P$），给定架构与训练目标的渐近平台 $c_{\infty}$ 对模型规模、数值精度、权重衰减及谱正交优化器（如 `Muon`）保持稳健，可作为该目标协议的固有供给效率标尺。
- 目标谱系权衡：自回归（`AR`）沿确定性前缀寻址，单参容量 $c_{\infty}$ 最高但泛化窗口 $W$ 最窄且缺乏双向共进化上下文；部分掩码（`MLM`）至全区间均匀掩码扩散（`MDM`）随条件组合随机性增加，$c_{\infty}$ 单调下降而受控窗口 $W$ 显著展宽。故同一扩容操作在宽窗口目标下增益可复用表征，在窄窗口过容区则可能提前触发个体记忆反转。

### 2. 梯度信噪比动力学与轨迹坍缩
在自然语料上，跨折叠共享规律在全库 $N$ 条样本上同向叠加，家族约束在同源簇内叠加，个体细节仅在单样本复现时孤立出现。三者悬殊的梯度信噪比驱动学习依次经历共享规律快充期（$0 < E \le E_{\mathrm{gen}}$，$\Delta h_{\mathrm{shared}}^{\mathrm{cal}}$ 迅速上升而 $\Delta h_{\mathrm{individual}} \approx 0$）、家族约束沉淀期（$\Delta h_{\mathrm{family}}$ 持续增长且 $\Delta_{\mathrm{cal}} \le \Delta_{\mathrm{cal}}^*$）与过容记忆接管期（$\Delta_{\mathrm{cal}} > \Delta_{\mathrm{cal}}^*$）。由于不同模型规模与训练轮数写入个体细节的速率不同，单纯以训练轮数 $E$ 或参数量 $P$ 作横轴无法对齐泛化衰退起点；改以已吸收的个体增益 $\Delta h_{\mathrm{individual}}$ 对齐训练轨迹时，同语料跨规模的校准陌生折叠增益收敛至共同演化轨迹。

### 3. 表示接口守恒与主干三轴分工
表示接口受三条信息守恒约束：（i）固定总参 $P$ 下，单残基词表（$V = 20$）避免大子词或多肽静态嵌入表稀释主干计算容量并保持残基级几何对齐；（ii）由数据处理不等式，连续刚体不变相对几何输入优于离散结构码本量化，配合训练期模态随机丢弃可阻断静态坐标捷径；（iii）仅在训练期挂载轻量连续几何辅助预测头，可将末层梯度秩拓宽至单点分类单纯形（秩 $V - 1$）之外以抵御顶层几何擦除，且不增加推理参数开销。在此接口上，主干机制沿三个正交维度分工：

| 架构维度 | 代表机制 | 对参数 $P$ 与供给 $c$ 的作用 | 供需功能定位 |
| :--- | :--- | :--- | :--- |
| 计算深度复用 | 权重共享循环层（`Looped`） | 保持 $P$ 与 $c_{\infty}$ 不变，增加激活计算深度 | 在容量受限或强高阶耦合任务中深化规律提取，不放大噪声存储上限 |
| 深度选择性路由 | 注意力残差与多流路由（`AttnRes` / `mHC`） | 保持参数规模，改善跨层特征直达性 | 解耦中层非局域三维几何表征与末层词元预测头，抑制顶层几何擦除 |
| 稀疏参数扩展 | 稀疏专家（`MoE`）与局部查表（`Engram`） | 固定激活参数 $P_{\mathrm{active}}$ 下扩展总参 $P$ | 在高家族多样性（高 $M$）与宽窗口目标下，低算力成本扩充 $K_{\mathrm{family}}$ 容量供给 |

---

## 四、需求辨识、先验定容与可证伪闭环

### 1. 供需比、先验定容与跨供给互易坍缩
对净可复用需求为正的预测任务，定义无量纲信息供需比 $\eta$ 为有效参数供给与净可复用需求之比；令 $\eta = 1$ 给出供需匹配参数规模 $P^*(M)$，并以留出集校准惩罚护栏 $\Delta_{\mathrm{cal}} \le \Delta_{\mathrm{cal}}^*$ 约束有效表征运行区：

$$
\eta \;=\; \frac{c\, P}{\big[\,K_{\mathrm{reuse}}(M) - B_{\mathrm{ext}}\,\big]_+}, \qquad P^*(M) \;=\; \frac{\big[\,K_{\mathrm{shared}} + A M^{\alpha} - B_{\mathrm{ext}}\,\big]_+}{c}, \qquad \Delta_{\mathrm{cal}} \;\le\; \Delta_{\mathrm{cal}}^* \tag{4a}
$$

在有限训练预算下，式 (4a)–(4b) 中的 $c$ 取对应预算下标定的单参有效供给（充分训练极限下取 $c_{\infty}$）。$\eta = 1$ 界定的是可复用信息供需匹配尺度，而非下游任务必然骤降的刚性悬崖：当 $\eta \ll 1$ 时容量欠缺限制可复用规律吸收；越过 $\eta \approx 1$ 后，新增容量的边际收益由可复用规律（$\Delta h_{\mathrm{reuse}}$）转向个体细节（$\Delta h_{\mathrm{individual}}$），在宽窗口校准态（$\Delta_{\mathrm{cal}} \ll \Delta_{\mathrm{cal}}^*$）下泛化增益平滑趋近语料渐近上限 $\Delta h_{\mathrm{reuse}}^{\infty}$，而在窄窗口过容态下则越过 $\Delta_{\mathrm{cal}}^*$ 发生退化。传统算力缩放律（$P \propto C^{a}$）忽略目标单参供给 $c$、外部卸载 $B_{\mathrm{ext}}$ 与家族亚线性需求 $A M^{\alpha}$，因而在低 $c$ 目标上系统性欠容，在高 $c$ 多轮窄窗口目标上过容退化。

记固定语料与训练预算下可复用增益 $\Delta h_{\mathrm{reuse}}(P)$ 达到渐近上限固定高分位（$1 - \varepsilon$）的实测饱和容量为 $P_{\mathrm{sat}}$。因 $K_{\mathrm{reuse}}$ 仅取决于语料与预测任务，而 $c$ 由纯随机池独立标定（式 3），在同一纯序列语料（$B_{\mathrm{ext}} = 0$）上更换具有不同单参供给效率的模型配置 $A, B$ 时，其饱和容量之比满足零自由参数互易律，且不同配置的学习曲线在无量纲供需比 $\eta$ 轴上坍缩为共同主曲线：

$$
\frac{P_{\mathrm{sat}, B}}{P_{\mathrm{sat}, A}} \;=\; \frac{c_A}{c_B}, \qquad \frac{\Delta h_{\mathrm{reuse}}(P)}{\Delta h_{\mathrm{reuse}}^{\infty}} \;=\; \Phi(\eta) \tag{4b}
$$

式 (4b) 消除了“用同一配置既拟合需求又预测自身容量”的循环消去，使有效信息供给 $c P$ 成为可独立证伪的物理状态变量。

### 2. 可复用需求的无常数辨识与前瞻闭环准则
在严禁使用 $B_{\mathrm{corpus}} = D \cdot \Delta h$ 充当需求的前提下，语料可复用需求 $K_{\mathrm{reuse}}$（$\mathrm{bits}$）通过两条无需经验换算常数的独立路径测定：
1. 容量饱和辨识：在固定独立词元预算 $D$ 与曝光轮数 $E$ 的嵌套家族子集（$M_1 < M_2 < \dots$）上，由已标定供给效率 $c_A$ 的基准模型扫描实测饱和容量 $P_{\mathrm{sat}, A}(M)$，直接定出 $K_{\mathrm{reuse}}(M) = c_A\,P_{\mathrm{sat}, A}(M) = K_{\mathrm{shared}} + A M^{\alpha}$。
2. 单遍序贯编码长度积分（Prequential MDL）：沿足容探测模型的首遍在线学习轨迹（$E \le 1$，每个独立样本仅预测一次、不发生重复曝光，从而排除 $K_{\mathrm{individual}}$ 记忆），将参数更新前的在线交叉熵 $L_{\mathrm{online}}(u)$ 相对收敛平台 $L_{\infty}$ 的超额编码长度对已见词元数 $u$ 积分：

$$
K_{\mathrm{preq}} \;=\; \int_{0}^{D} \big[\,L_{\mathrm{online}}(u) - L_{\infty}\,\big]_+\,du \tag{4c}
$$

一旦某条可复用规律被模型习得，后续同源序列的在线损失即贴近 $L_{\infty}$，不再贡献超额面积；故式 (4c) 天然遵守“同源复用不重复计费”，直接以严格 $\mathrm{bits}$ 给出包含优化轨迹开销的需求紧上界，与容量饱和辨识互为独立校验。

任何将 InfoSD 应用于新语料或新模态的前瞻性实验检验，遵循三项盲测闭环准则：
- 需求解耦盲测：固定去重词元量 $D$ 与训练轮数，仅用低家族覆盖子集拟合 $(K_{\mathrm{shared}}, A, \alpha)$ 并冻结参数，前瞻预测未参与拟合的高家族覆盖语料（$M' \gg M$）的饱和容量 $P_{\mathrm{sat}}(M')$。
- 跨供给互易盲测：固定同一自然语料，由单一基准配置锁定 $\widehat{K}_{\mathrm{reuse}}$，再仅凭纯随机池独立测定的 $c_B$ 零参数预测异构目标或架构的 $\widehat{P}_{\mathrm{sat}, B} = \widehat{K}_{\mathrm{reuse}} / c_B$ 并检验式 (4b) 坍缩。
- 配对打乱条件干预：检验外部条件（三维结构或同源上下文）的信息贡献时，严格匹配模态曝光率与辅助计算开销，通过“真实配对 vs. 跨样本打乱配对”与“低多样性 vs. 高多样性结构”对照，剥离真实序列与结构的对应增益和普通正则化效应。

### 3. 动态训练控制与跨尺度策略外推
- 双时钟解耦与收官判据：跨不同语料规模 $D$ 与批大小 $B$，可复用规律 $\Delta h_{\mathrm{reuse}}^{\mathrm{cal}}$ 的提取由梯度更新步数 $t = ED/B$ 驱动，而个体细节 $\Delta h_{\mathrm{individual}}$ 的写入受过剩供给 $(\eta - 1)_+$ 门控下的样本重复轮数 $E$ 驱动。因两套时钟随 $D$ 缩放比例不同，小语料的绝对达峰轮数不可闭式外推至大语料；大规模多轮训练应在恒定学习率平台期实时监测留出集边际增益斜率（$d\Delta h_{\mathrm{shared}}^{\mathrm{cal}}/dE,\, d\Delta h_{\mathrm{family}}/dE$）与 $\Delta_{\mathrm{cal}}(E) \le \Delta_{\mathrm{cal}}^*$，待可复用边际斜率趋平后再切入退火收官。
- 中途目标与辅助损失切换：（i）训练中途切换序列主目标（$\mathcal{O}_1 \to \mathcal{O}_2$）使有效容量上限发生阶跃 $c_{\infty}(\mathcal{O}_1)P \to c_{\infty}(\mathcal{O}_2)P$，向低 $c_{\infty}$ 目标切换会冲刷超出新上限的细粒度参数记忆以换取新协议校准，保持或微调同级 $c_{\infty}$ 则维持原有知识装载；（ii）接入正交几何或物理辅助损失须自起点联训，或先冻结主干预热新头再平滑爬坡权重，避免随机初始化头向已收敛隐层倒灌高范数梯度噪声。
- 跨尺度策略外推双准则：小规模先导实验测得的训练策略或特化续训（Mid-training）优劣排序可外推至大规模模型，当且仅当满足两条无量纲对齐条件：（i）等相区对齐（Iso-$\eta$），先导实验与目标任务处于同一供需相区（$\mathrm{sign}(\eta_{\mathrm{pilot}} - 1) = \mathrm{sign}(\eta_{\mathrm{target}} - 1)$，常规预训练与特化续训统一对齐于 $\eta \le 1, \Delta_{\mathrm{cal}} \approx 0$ 且家族覆盖度充足），防止小池过容区的正则洗噪伪红利在大语料足容/欠容区反号；（ii）等相位对齐（Iso-Phase），目标切换或续训分叉点统一锚定学习率调度的相对相位 $\phi \in [0, 1]$（如稳态平台后段），而非绝对步数或轮数。

---

## 五、基准标定常数与实证锚点

### 1. 基础序列目标的供给效率与泛化窗口
在单残基词表（$V = 20$）标准 Transformer 主干、数据充分可饱和区（`0.5M–150M` 参数）标定的基准常数：

| 训练目标 | 似然评测协议 | 峰值 / 渐近单参供给 $c_{\infty}$ (`bits/param`) | 受控中位泛化窗口 $W$ | 掩码率校准特征 |
| :--- | :---: | :---: | :---: | :--- |
| `AR` | 精确链式自回归似然 | `3.45 / 2.98` | `6.3` | 仅单向前缀校准 |
| `MLM-15%` | 15% 掩码条件伪似然 | `0.75 / 0.70` | `23.5` | 低掩码表征校准，高掩码采样失准 |
| `MLM-30% / 50%` | 同掩码率条件伪似然 | `0.49 / 0.47`；`0.28 / 0.27` | — | 仅在对应训练掩码率附近局域校准 |
| `MDM`（均匀掩码） | 16 层掩码率顺序平均似然 | `0.27 / 0.27` | `137.7` | `(0, 1]` 全区间掩码率校准 |

### 2. 核心理论判据的实证锚点

| 理论判据 | 实证定量结果 |
| :--- | :--- |
| 可饱和区 $c_{\infty}$ 稳健性与窗口反转 | 随机池可饱和区内，跨越 `FP32/BF16`（`+0.015`）、权重衰减（`-0.008`）与 `Muon` 谱正交优化（`0.97–1.04×`），$c_{\infty}$ 保持稳健；目标间近 `22` 倍的受控窗口差异（`6.3` vs `137.7`）使 `35M` 模型 `4×` MoE 扩容在 `MLM-15%` 下提升突变预测（`0.1207 → 0.1402`），而在 `AR` 下触发严重失校准并反转恶化（`0.0896 → 0.0618`，$\Delta_{\mathrm{cal}}: 0.233 \to 8.070$） |
| 接口守恒与连续几何供给 | 等总参下子词或三肽大词表侵占 `20.0%–35.9%` 总参并拉低远缘泛化；推理期连续三维结构输入较离散结构码本多挽回 `+0.328 bits/res`，训练期 `50%` 模态随机丢弃将坐标捷径失校准压低 `5.7×` |
| 个体记忆对齐与校准护栏 $\Delta_{\mathrm{cal}}^* = 0.25$ | 以 $\Delta h_{\mathrm{individual}}$ 对齐轨迹可解释跨规模 `AR` 模型 `94.8%` 的校准陌生折叠增益方差（合成池 $R^2 = 0.974\text{–}0.985$）；越过经验护栏 $\Delta_{\mathrm{cal}} > 0.25\;\mathrm{bits/res}$ 伴随末层埋藏度探针 $R^2$ 跌落 `40%–53%`（$\rho = -0.871$）及高相似度生成复现，而 $\Delta_{\mathrm{cal}} \le 0.25$ 区间低温生成训练集复现率为 `0.0%` |
| 开源语料流量饱和与亚线性家族需求 | `76` 个开源蛋白模型在 UniRef50（`17.28B` 残基）上的累计预测节省量 $B_{\mathrm{corpus}}$ 在 `27.1–29.1 Gbit` 趋于平台（单参节省由 `8M` 的 `1,425` 降至 `15B` 的 `1.79 bits/param`）；陌生折叠增益在 `650M` 后趋平，更大规模边际收益主要集中于亚线性家族项 $K_{\mathrm{family}}(M) \propto M^{\alpha}$（实测 $\hat{\alpha} = 0.775$） |
| 先验定容对比 4 组同预算经验缩放律 | 在 `1.05B` 零泄漏语料、`14` 轮（`14.68B` 词元）同预算受控对比中，经验因果律 `155M → 420M AR` 扩容后个体记忆上升（$\Delta h_{\mathrm{individual}}: 0.261 \to 0.469$）且陌生折叠泛化倒退（$\Delta h_{\mathrm{shared}}^{\mathrm{cal}}: 0.2845 \to 0.2649$，MegaScale `0.167 → 0.095`）；经验 `182M MLM` 明显欠容；等激活算力 `1.74B` 稠密 `MLM-15%` 在序列似然与 ProteinGym-217 均值（`0.302` vs `0.306`）上与定容模型持平，但在未见折叠 MegaScale 冻结探针（`0.416` vs `0.517`）、Domainome 探针（`0.337` vs `0.405`）、末层埋藏度保持（`0.342` vs `0.498`）及长程接触（AUROC `0.528` vs `0.627`）上均低于 `2.93B`（`978M` 核心）InfoSD 设计模型 |

---

## 六、向通用基础模型的推广

剥离蛋白质序列与三维结构载体，供需母式 (1) 与辨识坍缩方程 (4a)–(4c) 构成跨模态基础模型学习的通用信息账本：检索增强与长上下文条件注入对应抬升外部供给 $B_{\mathrm{ext}}$ 以卸载静态参数记忆；语料去重与质量过滤对应在保持领域覆盖多样性 $M$ 的前提下削减个体噪声 $K_{\mathrm{individual}}$；窄域微调遗忘对应有限容量 $c P$ 向局部家族簇 $K_{\mathrm{family}}$ 的重分配；权重共享循环深度与推理期扩展计算对应在不增加参数噪声容量上限 $c_{\infty}P$ 的前提下提升复杂可复用规律 $K_{\mathrm{reuse}}$ 的提取效率；而稀疏专家路由与外部键值记忆则对应在恒定激活算力下顺应亚线性知识尾项 $O(M^{\alpha})$ 扩展总存储供给。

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
