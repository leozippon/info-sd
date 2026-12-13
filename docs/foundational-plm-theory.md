
# 基础模型的信息供需理论（InfoSD）

信息供需理论（InfoSD）在全局比特尺度上分析基础模型预训练的信息平衡，并向后训练和推理计算自然延展。上篇建立领域无关的通用原理，下篇给出蛋白质领域的物理量标定、闭环验证实验、全库外推预训练与多位点突变适配方案。入门推导见 [information-supply-demand-primer.md](information-supply-demand-primer.md)，前期实验记录见 [manuscript-cn.md](manuscript-cn.md)。

---

## 上篇：通用原理

智能的本质是消除不确定性。真实环境由未知的数据分布刻画，其不确定性由熵度量 [1]，模型通过拟合这一分布，在未见样本上实现熵降。模型只能用有限的参数比特编码统计结构，从最耗费比特的单样本硬记到以极少比特广泛复用的普适规律，压缩率越高，单位比特在未见样本上带来的熵降越大，智能效率越高 [2–4]。对于具有天然簇结构的数据，这一连续区间按复用范围与渐近阶数划分为单样本残差（`Instance`）、簇规律（`Cluster`）和全局规律（`Global`）三项。训练中单条样本的梯度同时包含共性规律与个体残差，多样本迭代使残差梯度相互抵消、共性梯度同向累加，模型因此优先学到高压缩率的可复用规律，且所见样本与簇越丰富，留存规律的普适性越强。当参数容量超出可复用规律总量且反复训练时，多余容量会硬记单样本残差，引发置信度失准与隐层表征退化，而模型结构与训练决定了单位参数容量与这一退化边界。由此，预训练配置参数容量以拟合数据分布，后训练向目标任务重分配容量并调整输出分布，推理期则在固定参数下逐步引入中间条件，分步降低单条样本的预测熵。

### 一、信息供需平衡

全文的信息物理量按尺度分为三类（同一主符号带不同上下标时单位不变）：

| 量纲尺度 | 单位 | 主符号 | 物理含义 |
| :--- | :---: | :--- | :--- |
| 全局信息量 | $\mathrm{bits}$ | $K$、$B_{\mathrm{ext}}$、$cP$ | 语料与各层规律的描述长度、外部条件信息量及参数总容量 |
| 单位自由度信息 | $\mathrm{bits/unit}$ | $H_0$、$L$、$\Delta h$、$\Delta_{\mathrm{cal}}$ | 先验熵、各集平均负对数似然、三层预测熵降及置信度校准误差 |
| 单位参数容量 | $\mathrm{bits/param}$ | $c$ | 平均每参数有效存储的信息量 |

#### 1.1 信息需求分解
设从具有簇结构的数据分布中采样 $N$ 条样本，总自由度为 $D$（如离散总词元数或连续总坐标维数），潜在簇数为 $M$。选定参考分布 $p_0$ 并记单位自由度的先验熵为 $H_0$，描述整份语料所需的总信息量 $K$ 分解为 [5,6]：

$$
K \;=\; \underbrace{K_{\mathrm{global}} + K_{\mathrm{cluster}}}_{K_{\mathrm{reuse}}} \;+\; K_{\mathrm{instance}} \;\le\; D H_0 \tag{1}
$$

其中，$K_{\mathrm{global}}$ 为跨所有簇通用的全局规律，$K_{\mathrm{cluster}}$ 为同一簇或部分簇共享的簇规律，两者均可迁移至未见样本，合称可复用信息 $K_{\mathrm{reuse}}$ [7]。$K_{\mathrm{instance}}$ 为扣除可复用规律后的单样本残差，不可跨样本复用。

由相对熵与互信息的不变性 [7,8]，$K_{\mathrm{reuse}}$ 仅取决于样本间的统计相依结构，对坐标变换和观测分辨率保持不变，分辨率依赖完全落在 $K_{\mathrm{instance}}$ 上：
- 离散变量在符号集大小为 $V$、取均匀先验时，$H_0 = \log_2 V$。
- 连续变量在先验标准差为 $\sigma_0$、容许失真为 $\epsilon$ 时，由率失真理论给出 $H_0 = \log_2(\sigma_0 / \epsilon)$ [8,9]。令 $\epsilon \to 0$ 时，$K_{\mathrm{reuse}}$ 保持有限常数，而 $K_{\mathrm{instance}}$ 趋于无穷。

这一分解区分了降低训练损失与数据压缩。唯有跨样本累计消除的不确定性超过自身编码长度的部分才能缩短总描述长度。硬记 $K_{\mathrm{instance}}$ 虽能压低训练损失，却只是将样本残差转存入参数，既不缩短总描述长度，也不产生泛化。只有编码 $K_{\mathrm{reuse}}$ 才构成压缩并产生泛化，其中 $K_{\mathrm{global}}$ 决定跨未知簇的通用能力，$K_{\mathrm{cluster}}$ 决定特定簇内的专门能力。

#### 1.2 三层熵降分解
预测分布 $p$ 相对参考分布 $p_0$ 的单位自由度熵降为 $\Delta h = \mathbb{E}[\log_2(p / p_0)] = H_0 - L$（单位 $\mathrm{bits/unit}$），其中 $L$ 为平均负对数似然。在离散分类中为交叉熵下降 $\log_2 V - L$，在解释方差比为 $R^2$ 的连续高斯预测中，$\epsilon$ 自动约掉，化为 $-\frac{1}{2}\log_2(1 - R^2)$。按样本的簇归属将评测数据分为训练集（$T$）、同簇留出集（$H$，已见簇的未见样本）和未知簇留出集（$F$，未见簇样本），记平均损失分别为 $L_T, L_H, L_F$。对应式 (1) 的三项需求，预测熵降恒等分解为：

$$
H_0 - L_T \;=\; \underbrace{(H_0 - L_F)}_{\Delta h_{\mathrm{global}}} \;+\; \underbrace{(L_F - L_H)}_{\Delta h_{\mathrm{cluster}}} \;+\; \underbrace{(L_H - L_T)}_{\Delta h_{\mathrm{instance}}}, \qquad \Delta h_{\mathrm{reuse}} \;=\; H_0 - L_H \tag{2}
$$

由于同一套规律 $K_{\mathrm{reuse}}$ 会在大量样本上重复生效，整份语料上的累计熵降恒满足 $D\,\Delta h_{\mathrm{reuse}} \gg K_{\mathrm{reuse}}$，比值 $D\,\Delta h_{\mathrm{reuse}} / K_{\mathrm{reuse}}$ 即规律的平均复用倍数。

#### 1.3 供需匹配关系
模型通过网络参数和推理期外部输入提供预测所需的信息。设总参数量为 $P$，平均每参数有效存储的信息量为 $c$（单位 $\mathrm{bits/param}$，充分训练的渐近上限为 $c_{\infty}$）[10–12]，推理期外部条件输入提供的可复用信息量为 $B_{\mathrm{ext}}$。无量纲供需比 $\eta$ 与匹配参数规模 $P^*$ 定义为：

$$
\eta \;=\; \frac{c\,P}{\big[\,K_{\mathrm{reuse}} - B_{\mathrm{ext}}\,\big]_+}, \qquad P^* \;=\; \frac{\big[\,K_{\mathrm{reuse}} - B_{\mathrm{ext}}\,\big]_+}{c} \tag{3}
$$

当 $\eta < 1$ 时，参数容量不足以覆盖净可复用需求。当 $\eta = 1$ 时，参数供给与净需求匹配，对应规模 $P^*$。当 $\eta > 1$ 时，过剩容量不再有新的可复用规律可学，转而硬记训练样本中的 $K_{\mathrm{instance}}$。参数编码的对象是规律自身的最小描述长度 $K_{\mathrm{reuse}}$ 而非语料累计熵降，因此不能将 $D\,\Delta h_{\mathrm{reuse}}$ 代入式 (3) 充当 $K_{\mathrm{reuse}}$，$D\,\Delta h_{\mathrm{reuse}} / P$ 也只是每参数累计节省比而非单位参数容量 $c$。

---

### 二、信息需求

#### 2.1 簇间幂律增长
式 (1) 的三项信息需求随语料规模服从不同渐近阶数。全局规律 $K_{\mathrm{global}} = O(1)$ 有常数上界，簇规律 $K_{\mathrm{cluster}}$ 随簇数 $M$ 亚线性或线性增长，单样本残差 $K_{\mathrm{instance}} = O(N)$ 随样本数线性增长。当各簇均充分采样时，若簇间彼此独立，总簇需求随 $M$ 线性相加。若不同簇从同一重尾分布的局部基序库中组合共享模块（如幂律 Beta 特征过程 [13]），总簇需求随 $M$ 呈亚线性幂律增长：

$$
K_{\mathrm{cluster}} \;=\; A\,M^{\alpha}, \qquad 0 < \alpha \le 1 \tag{4}
$$

其中 $A$ 为单簇饱和信息量，簇间独立无共享时 $\alpha = 1$，存在跨簇共享时 $\alpha < 1$。跨簇共享下扩大 $M$ 会使多簇共用的中间规律从单一簇偏置中分离出来，使未知簇增益 $\Delta h_{\mathrm{global}}$ 随 $M$ 单调上升并收敛于常数上界。

#### 2.2 簇内对数增长
有限语料的簇需求同时取决于簇数 $M$ 与簇内样本数。仅含单条样本的孤立簇无法区分簇内共性与个体残差，可压缩簇信息为零。随着簇内样本增加，簇内共性逐步从 $K_{\mathrm{instance}}$ 转化为 $K_{\mathrm{cluster}}$。由 Clarke–Barron 渐近定理 [14]，单簇信息量随簇内样本数呈对数增长，并在有限精度或离散簇结构下收敛至饱和上限 $A$ [7]。记样本数为 $n$ 时的单簇饱和度为 $s(n) \in [0, 1]$（$s(1) = 0$，随 $\ln n$ 增长并趋于 $1$）。在各簇样本数分别为 $n_1, \dots, n_M$ 的有限语料中，按饱和度折算相加后代入式 (4)，总簇需求为：

$$
K_{\mathrm{cluster}} \;=\; A\Biggl(\sum_{m=1}^{M} s(n_m)\Biggr)^{\!\alpha} \tag{5}
$$

#### 2.3 联合输出叠加
当输出端联合预测多个目标变量时，由链式法则 [1,8]，总可复用需求叠加为主目标规律与附加目标的条件规律之和。

#### 2.4 序贯编码测定
预测熵降 $\Delta h_{\mathrm{reuse}}$ 不能直接乘以经验常数折算 $K_{\mathrm{reuse}}$。依据序贯最小描述长度（Prequential MDL）原理 [15–17]，将总数据量为 $D$ 的语料跨簇随机打乱，令容量充足（$cP > K_{\mathrm{reuse}}$）的模型在未见样本上逐段预测后再更新参数，高于终点损失 $L(D)$ 的累计超额损失直接以 $\mathrm{bits}$ 给出语料可复用需求：

$$
K_{\mathrm{reuse}} \;=\; \int_{0}^{D} \bigl(L(u) - L(D)\bigr)\,du \tag{6}
$$

其中 $L(u)$ 为训练数据量为 $u$ 时模型在同分布未见样本上的预测损失（$L(0) = H_0$，$L(D) = L_H$）。评估样本均未参与此前参数更新，因此排除了单样本记忆干扰。随机打乱后，单样本孤立簇在后续数据中不再重现，对损失下降无贡献，多样本簇则随重现次数累加当前样本数下可辨识的信息量。

当全库规模过大、不便直接全量测定时，可在无混杂的小规模子集上分别控制簇数与簇内样本数外推：先固定相同的单簇样本数、改变簇数 $M$ 测定 $K_{\mathrm{global}}, \alpha$（单簇样本充足时同时定出 $A$），再固定簇数、改变单簇样本数测定单簇饱和度 $s(n)$，最后将全库各簇样本数 $n_1, \dots, n_M$ 代入式 (1) 与式 (5) 求得总可复用需求。

---

### 三、信息供给

#### 3.1 参数容量
单位参数容量 $c$ 随训练步数递增，并受渐近上限 $c_{\infty}$ 约束（$c \le c_{\infty}$）。渐近上限 $c_{\infty}$ 对应统计力学中的 Gardner 关联存储容量 [10,18]，由模型结构与训练方式共同决定。在同一模型族内，当内部各模块参数随总参数量 $P$ 等比例缩放时，$c_{\infty}$ 对 $P$ 保持不变，总物理容量 $c_{\infty}P$ 与 $P$ 成正比。若静态词表嵌入等非主干模块改变了参数分配比例，总参数口径下的 $c_{\infty}$ 将随之改变。

在无跨样本规律（$K_{\mathrm{reuse}} = 0$）的独立随机数据（总数据量为 $D$，先验熵为 $H_0$）上训练模型时，训练损失低于 $H_0$ 的部分全部由参数硬记提供，单位参数容量为：

$$
c \;=\; \frac{D\,\big[\,H_0 - L_T\,\big]_+}{P} \tag{7}
$$

测定渐近上限 $c_{\infty}$ 需满足两项条件。一是随机数据总熵远大于待测容量上限（$D H_0 \gg c_{\infty}P$），防止样本集被完全记忆造成容量低估。二是训练持续至损失充分收敛，防止将记忆阶段启动前的低写入量误作容量上限。同理，在有限规模的自然语料和有限步数下，$D\,\Delta h_{\mathrm{instance}} / P$ 受语料残差总量与训练进度限制，参数未装满时的低数值并不代表 $c_{\infty}$ 随 $P$ 下降。

#### 3.2 外部条件输入
推理期向模型提供外部条件输入时，模型只需预测条件分布中尚未被外部输入解释的剩余不确定性，参数需承担的净需求由 $K_{\mathrm{reuse}}$ 降至 $[K_{\mathrm{reuse}} - B_{\mathrm{ext}}]_+$。在同一语料上分别按无条件与给定外部条件运行式 (6) 测定可复用需求，两次总比特数之差即给出 $B_{\mathrm{ext}}$。

---

### 四、训练动力学

![训练过程中的分层熵降与泛化时间窗口](figures/window-entropy-dynamics.png)

![欠容区不同参数规模的增益截断与全局收敛变化](figures/undercapacity-scaling-theory.png)

![足容与过容区不同参数规模的增益封顶与记忆前移](figures/overcapacity-scaling-theory.png)

#### 4.1 泛化时间窗口
梯度下降中，全局规律在全部样本上相干累加，簇规律在同簇样本上相干累加，单样本残差则跨样本非相干抵消 [19]。因此模型先在特征轮数 $E_{\mathrm{gen}}$ 内学完全局规律并继续吸收簇规律，直至容量过剩且重复训练至特征轮数 $E_{\mathrm{mem}}$ 时，才显著硬记单样本残差。两者的比值定义了无量纲泛化时间窗口：

$$
W \;=\; \frac{E_{\mathrm{mem}}}{E_{\mathrm{gen}}} \tag{8}
$$

#### 4.2 参数对数增益
在给定语料内部，将可复用规律按每比特消除的预测不确定性从大到小排列，全局规律 $K_{\mathrm{global}}$ 位于最前端，各簇规律 $K_{\mathrm{cluster}}$ 依簇样本占比向长尾递减。在自然层次数据中，排在第 $r$ 比特处的规律边际贡献通常服从 Zipf 幂律衰减，即正比于 $1/r$ [20,21]。无外部条件输入（$B_{\mathrm{ext}} = 0$）时，在同一模型族内等比例改变参数量 $P$，有效容量为 $cP$ 的模型优先学习前端高贡献规律，对边际贡献积分至容量上限 $\min(cP, K_{\mathrm{reuse}})$ 可得：

$$
\Delta h_{\mathrm{reuse}}(P) \;\propto\; \ln\min\bigl(cP,\, K_{\mathrm{reuse}}\bigr) \tag{9}
$$

#### 4.3 输出置信度校准
当容量过剩的模型开始记忆训练样本时，输出层往往先于隐层出现置信度过高，表现为分类 logit 范数增大或连续预测方差偏小。在未知簇留出集 $F$ 上对预测分布 $p$ 做温度缩放 $p_{\tau}(x) \propto p(x)^{1/\tau}$（$\tau > 0$）[22]，在离散分类下对应 logit 除以 $\tau$，在连续高斯预测下对应方差乘以 $\tau$。记温度 $\tau$ 下的负对数似然为 $L_F(\tau)$ 并取最优温度 $\tau^* = \arg\min_{\tau > 0} L_F(\tau)$，由指数族信息几何的广义勾股定理 [23]，原始损失 $L_F = L_F(1)$ 正交分解为：

$$
L_F \;=\; \underbrace{\min_{\tau > 0} L_F(\tau)}_{L_F^{\mathrm{cal}}} \;+\; \underbrace{D_{\mathrm{KL}}(p_{\tau^*} \,\|\, p)}_{\Delta_{\mathrm{cal}}} \tag{10}
$$

单纯放大末层输出权重只会推高 $\Delta_{\mathrm{cal}}$，不改变隐层表征和校准损失 $L_F^{\mathrm{cal}}$（均匀先验下令 $\tau \to \infty$ 即有 $L_F^{\mathrm{cal}} \le H_0$），扣除置信度膨胀后的真实全局增益为 $H_0 - L_F^{\mathrm{cal}}$。因此，$\Delta_{\mathrm{cal}}$ 度量输出层的置信度失准，$L_F^{\mathrm{cal}}$ 度量隐层的预测方向偏差。训练中监测到 $\Delta_{\mathrm{cal}}$ 超过临界阈值 $\Delta_{\mathrm{cal}}^*$，即可判定模型已进入过拟合退化阶段。

#### 4.4 隐层表征退化
容量过剩且持续训练时，输出层置信度失准会进一步发展为隐层表征退化。离散分类头将隐状态线性映射至 $V$ 维概率单纯形，因各类别概率之和恒为 $1$，回传至末层隐状态的梯度秩不超过 $V - 1$ [24]。当类别数较小（$V \ll d$）时，训练后期的低秩梯度会持续放大分类子空间权重，压缩与之正交的隐层表征。连续回归或流匹配输出头虽无单纯形秩限制，但在缺乏失真约束（$\epsilon \to 0$）时会消耗参数容量拟合浮点噪声。

不同规模模型累积单样本记忆的快慢不同，以训练轮数 $E$ 或参数量 $P$ 作横轴均无法统一刻画退化过程。改以已记忆的单样本残差 $\Delta h_{\mathrm{instance}}$ 作横轴时，同结构不同规模模型的校准泛化衰减轨迹重合为同一条单调下降曲线。

---

## 下篇：蛋白质实验

下篇在蛋白质序列与三维结构体系中检验并应用上述通用原理。第五章建立蛋白质语料的三层留出基准、随机序列容量测定与序贯需求测定工具。第六章在受控尺度上依次完成需求测量、供给测量以及供需对齐与训练动力学三组实验，逐一检验上篇的核心方程。第七章与第八章将闭环验证后的供需方程由小尺度标定外推至百亿词元级全库预训练和下游多位点组合突变设计，免去大规模模型穷举试错。

### 五、物理量标定

#### 5.1 三层留出集构建
在蛋白质语料中，离散符号集为二十种标准氨基酸（$V = 20$，$H_0 \approx 4.3219\;\mathrm{bits/res}$，末层分类单纯形梯度秩不超过 $19$），不同序列间的演化亲缘关系从近亲同源连续变化到远缘折叠拓扑。按序列同一性（`DIAMOND`）和三维结构拓扑相似度（`Foldseek TM < 0.50`）设置严格双阈值，将数据划分为训练集（$T$）、属于已见超家族但与训练序列远缘的未见同源集（$H$），以及三维折叠拓扑在训练中完全未见的未见折叠集（$F$）。统一测出三组样本的平均交叉熵 $L_T, L_H, L_F$ 后，代入式 (2) 计算三层预测增益，并在未见折叠集上求解式 (10) 的最优温度，得到 $L_F^{\mathrm{cal}}$ 与 $\Delta_{\mathrm{cal}}$。

为区分输出层置信度失准和内部表征损坏，每个检查点同步运行零样本突变似然排序、固定隐层权重的线性探针（热力学稳定性 $\Delta\Delta G$、溶剂埋藏度 $R^2$、长程接触）以及低温自由生成序列的训练集复现率三项独立测试，将隐层表征开始出现实质退化时的校准误差标定为临界阈值 $\Delta_{\mathrm{cal}}^*$。

#### 5.2 随机序列容量标定
在独立均匀采样的二十种氨基酸随机序列池上按式 (7) 标定单位参数容量，随机池总熵按总参数量 $P$ 成比例配置在每参数 `6–8 bits` 以上，防止样本集被完全背完造成数据饥饿截断。由于双向随机掩码与扩散去噪会大幅推迟单样本记忆的启动轮数，标定训练须持续越过记忆潜伏期直至训练损失彻底走平，方可读取渐近单位参数容量 $c_{\infty}$。

#### 5.3 序贯需求测定方案
针对不同精度要求与计算成本，蛋白质语料的可复用需求 $K_{\mathrm{reuse}}$ 按式 (6) 配合三种方案测定：

| 方案名称 | 具体做法 | 方法特点 |
| :--- | :--- | :--- |
| 分块序贯阶梯法 | 将语料跨簇随机打乱，取递增数据前缀分别用足容模型从头训练至校准最优，统一在未参与训练的同分布保留块上累加相对全量终点损失的超额面积 | 排除单样本记忆干扰，计算成本最高，用于小规模基准校准 |
| 互斥掩码多遍法 | 将每条序列的位置划分为若干互斥掩码组（如 `15%` 掩码分 7 遍覆盖全长），每遍仅在未参与训练的掩码组上计算预测损失，并在保留块上测定同遍收敛基线 | 无需多级从头重训，显著降低计算开销，用于多规模语料需求测定 |
| 单遍在线积分法 | 在大规模预训练第一遍（$E \le 1$，样本不重复）直接按式 (6) 累加每步参数更新前的超额损失 | 无额外计算开销。因单遍局部掩码尚未充分学完簇级规律，作为百亿词元全库需求的下界估计 |

---

### 六、闭环验证实验

本章基于三类受控数据基准开展闭环验证：

| 数据基准 | 构建方式                                                                                           | 数据规模                                                                         |
| :--- | :--------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------- |
| 随机池  | 按二十种氨基酸均匀分布或自然一阶频率独立采样，无位置关联与簇结构                                                               | 长 `256`，按 $D H_0 / P \ge 7\;\mathrm{bits/param}$ 成比例配置（另含 `2.01M` 残基自然频率对照集） |
| 合成池  | 按已知概率分布生成序列与配对结构，叠加全簇共享的全局序列规律、各簇特有的三维接触规律（可按指数 $\alpha \in (0, 1]$ 跨簇共享模块）与单样本随机残差            | 长 `256`，`4,096` 个训练簇（每簇 `96` 条，约 `100M` 残基）及 `512` 个未见测试簇                    |
| 自然池  | 从 `UniRef50` 与 `PDB` / `AlphaFoldDB` 中抽取经 CATH 或 Pfam 标注的同源子集，按 `5.1` 节序列与结构双阈值零泄漏切分 $T, H, F$ | 长 `50–384`，含 `25M` 残基 CATH 子集（`2,372` 簇，留出 `917` 个未见折叠簇）与 `240M` 残基扩展子集      |

每个数据池均准备 `3` 套互不重叠的独立抽样留出集用于取平均。

#### 6.1 需求测量

| 验证模块    | 实验设计                                                                                                                    | 实验结果                                                                                      | 实验进度            |
| :------ | :---------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------- | :-------------- |
| 序贯测量准确性 | 在随机池（$K_{\mathrm{reuse}} = 0$）与合成池（$\alpha \in \{0.5, 0.7, 1.0\}$）上，对比 `5.3` 节分块阶梯法与 7 遍互斥掩码法的实测值与解析真值                  | 随机池（`2.01M` 残基）分块法实测 `0.00071 bits/res`，7 遍法耗时约四分之一，中位泄露 `0.00061`（噪声限 `0.0040 bits/res`） | 部分完成（待补合成池阳性对照） |
| 簇间幂律增长  | 在自然池上严格固定单簇样本数 $n_0$，扫 $M \in \{16..512\}$ 以 7 遍法拟合式 (5) 的 $K_{\mathrm{global}}, A, \alpha$，由 $M \le 64$ 外推检验 $M = 512$ | 暂无                                                                                        | 待实验             |
| 簇内对数增长  | 在同一自然池上固定 $M = 64$ 个同源簇，扫单簇序列数 $n \in \{1..128\}$，结合已测得的 $K_{\mathrm{global}}, \alpha$ 以 7 遍法测定 $s(n)$ 并检验 $s(1) = 0$   | 暂无                                                                                        | 待实验             |

#### 6.2 供给测量

| 验证模块   | 实验设计                                                                      | 实验结果                                                                                                                           | 实验进度                             |
| :----- | :------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------- | :------------------------------- |
| 单位参数容量 | 在随机池上按式 (7) 训练等比主干（`0.1M–100M`，按模型宽度缩放并校准学习率）至收敛，检验 $c_{\infty}$ 对参数规模、精度、权重衰减与优化器的不变性  | `0.5M` 下 `AR`、`MLM-15%`、`MDM` 的 $c_{\infty}$ 分别约为 `3.0–3.5` [12]（`2M–35M` 保持稳定）、`0.70–0.75`、`0.27 bits/param`，对精度、权重衰减与优化器基本不变 | 部分完成（待补 `MLM/MDM` 多规模读数）         |
| 外部条件供给 | 在自然池上对比无结构输入、结构随机错配对照与两类防残差记忆的真实结构输入（离散结构词表，或每步加 `0.1–0.2 Å` 高斯坐标抖动的连续 $SE(3)$ 几何），择优由无结构与有结构两次序贯需求（式 6）之差测定 $B_{\mathrm{ext}}$ | 未见折叠集上，真实三维结构相对纯序列与错配结构带来 `0.78–1.23 bits/res` 的条件熵降                                                                           | 部分完成（待补总比特差值 $B_{\mathrm{ext}}$） |

#### 6.3 供需对齐与训练动力学
统一实验配置锁定如下：

| 配置     | 具体设定                                                                                                                                                                                                                   |
| :----- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 数据与留出集 | 从自然池抽取总词元同为 `16M` 残基的三份训练集：少簇纯序列集（`M = 64`）、多簇纯序列集（`M = 1,024`）与少簇配结构集（同 `M = 64` 序列全程提供 `6.2` 节选定的结构输入），共用 `3` 套互不重叠的零泄漏留出集 $H, F$（每套各 `1,024` 条） |
| 对照实验组  | 共 `6` 组配置：少簇纯序列集跑 `AR`、`MLM-15%`、`MDM`（改变 $c$），多簇纯序列集跑 `AR`、`MLM-15%`（改变 $K_{\mathrm{reuse}}$），少簇配结构集跑 `MLM-15%`（引入 $B_{\mathrm{ext}}$）。开训前由 `6.1`、`6.2` 节独立测出各组净需求与 $c$，按式 (3) 预先算出每组的理论匹配规模 $P^*$                    |
| 等比主干网格 | 固定 `V = 20` 词表，令隐藏维恒为层数的 `32` 倍、注意力头数等于层数（单头维数 `32`）、前馈维数恒为隐藏维的 `3` 倍，取层数 `1, 2, 3, 4, 5, 6, 8, 10, 13, 16`，构成 `15k`、`0.11M`、`0.36M`、`0.86M`、`1.67M`、`2.89M`、`6.83M`、`13.3M`、`29.3M`、`54.6M` 共 `10` 档参数网格（总计 `60` 次训练） |
| 训练与检查点 | 统一批大小 `64k` 词元/步、`Muon`（二维矩阵）加 `AdamW` 优化器、权重衰减 `0.01`，按模型宽度缩放并校准学习率，采用恒定学习率加末段退火训练至充分收敛（如 `150` 轮），在 $E \in \{0, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 80, 150\}$ 保存检查点 |
| 同步评测指标 | 所有检查点评测 $L_T, L_H, L_F, L_F^{\mathrm{cal}}, \Delta_{\mathrm{cal}}$，并在整数检查点同步运行突变排序（`MegaScale` / `ProteinGym`）、隐层线性几何探针（埋藏度 $R^2$、长程接触）与低温自由生成复现率                                                                      |

在同一批训练任务上同时检验以下四项规律：

| 验证模块    | 观测判据                                                                                                                               | 实验结果 | 实验进度 |
| :------ | :--------------------------------------------------------------------------------------------------------------------------------- | :--- | :--- |
| 参数对数增益  | 检验拐点左侧未过容量区（$\eta < 1, \Delta_{\mathrm{cal}} \approx 0$）$\Delta h_{\mathrm{reuse}}$ 是否均随 $\ln P$ 线性上升（式 9）                         | 暂无   | 待实验  |
| 供需匹配闭合  | 对比各组在参数轴 $P$ 上相差数倍至十倍的饱和拐点，再将横轴统一除以预先算出的 $P^*$ 换算为供需比 $\eta$（式 3），检验饱和拐点及窄窗口 $\Delta_{\mathrm{cal}}$ 抬头起点是否对齐在 $\eta \approx 1$ 附近 | 暂无   | 待实验  |
| 训练动力学曲线 | 按检查点绘制与第四章三张理论图一一对应的实测损失曲线，依次验证三层损失的分层写入与窗口分离（式 8）、欠容区的全局与簇规律截断，以及足容至过容区的增益封顶与 $E_{\mathrm{mem}}$ 前移                               | 暂无   | 待实验  |
| 过训退化坍缩  | 以已记忆残差 $\Delta h_{\mathrm{instance}}$ 为横轴，检验不同规模模型的泛化衰减曲线是否重合，以及越过式 (10) 阈值 $\Delta_{\mathrm{cal}}^*$ 后隐层几何探针与生成复现率是否同步退化          | 暂无   | 待实验  |

---

### 七、模型预训练

#### 7.1 语料构建
全量序列（`UniRef` 与宏基因组库）与高置信度三维结构（$\mathrm{pLDDT} \ge 70$ [25]）经去重及同源聚类（`MMseqs2` / `Foldseek`）后，分为两个版本：

| 语料版本 | 构建规则 | 用途 |
| :--- | :--- | :--- |
| 版本 A | 按 `5.1` 节双阈值剔除与留出集、突变基准集及结构分类集重叠的样本 | 理论检验与外部模型公平对比 |
| 版本 B | 保留完整的野生型同源家族与对应三维结构 | 下游蛋白质改造续训 |

#### 7.2 网络结构

| 结构模块 | 配置方案 | 设计原因 |
| :--- | :--- | :--- |
| 单残基词表 | 固定采用二十种标准氨基酸词表（$V = 20$） | 避免大词表挤占主干参数，保持序列位点与三维坐标一一对应 |
| 连续几何输入 | 用 $SE(3)$ 局部标架提取骨架与同源特征 [25,26]，训练期配合 `50%` 随机丢弃与坐标微扰 $\epsilon$ | 仅作条件输入提供 $B_{\mathrm{ext}}$，避免离散码本量化损失及输出结构词表 [27] 占用容量，防止模型死记精确坐标 |
| 几何辅助头 | 训练期附加预测溶剂埋藏度与残基距离的轻量回归头，推理期移除 | 突破 `20` 类分类头梯度秩不超过 `19` 的限制以保护深层几何表征，且不增加推理开销 |
| 稠密主干与跨层残差 | 稠密共享主干配合跨层注意力残差连接聚合中浅层表征 | 承载全局规律 $K_{\mathrm{global}}$，避开末层低秩压缩 |
| 循环层与稀疏专家 | 参数受限时使用权重共享循环层，大规模多簇时扩展稀疏专家（MoE） | 循环层不增加参数量 $P$ 而加深计算深度，MoE 不增加单步算力而扩大容量并隔离各簇更新以承载 $K_{\mathrm{cluster}}$ |

#### 7.3 全库外推定参

| 定参步骤 | 具体做法 | 输出结果 |
| :--- | :--- | :--- |
| 全库需求外推 | 在小规模同源子集上用 `5.3` 节互斥掩码多遍法依次标定 $K_{\mathrm{global}}, A, \alpha$ 与 $s(n)$，代入全库各簇样本数 $n_1, \dots, n_M$（式 1、式 5），并在预训练第一遍同步用单遍在线积分核对下界 | 全库可复用需求 $K_{\mathrm{reuse}}$（含 $K_{\mathrm{global}}$ 与 $K_{\mathrm{cluster}}$） |
| 容量下界与配比 | 将 $K_{\mathrm{reuse}}$、推理外部供给 $B_{\mathrm{ext}}$ 与 `6.2` 节标定的 $c_{\infty}$ 代入式 (3)，结合有限步数 $c < c_{\infty}$ 确定候选规模 | 参数下界 $P^* \ge [K_{\mathrm{reuse}} - B_{\mathrm{ext}}]_+ / c_{\infty}$ 及主干与 MoE 参数比例 |
| 多规模短程选型 | 围绕理论下界，以相同数据顺序与恒定学习率运行几档短程预实验（如 $0.5\times, 1\times, 2\times$），比较相同词元区间内的留出集增益斜率与 $\Delta_{\mathrm{cal}}$ | 给定算力下泛化斜率最高且 $\Delta_{\mathrm{cal}} \approx 0$ 的主训练规模 |

#### 7.4 训练监控

| 控制环节 | 执行准则 | 作用 |
| :--- | :--- | :--- |
| 退火时机 | 恒定学习率阶段异步监测三层增益、$\Delta_{\mathrm{cal}}$（式 10）与几何探针，待留出集增益趋缓且全程满足 $\Delta_{\mathrm{cal}} \le \Delta_{\mathrm{cal}}^*$ 时退火 | 在置信度失准演变为深层表征退化前结束主训练 |
| 供需状态对齐 | 小规模预实验与大规模训练均须处于未过拟合区（$\eta \le 1, \Delta_{\mathrm{cal}} \approx 0$）方可迁移超参数 | 避免把小语料过拟合时的正则化结论误用于大语料欠容场景 |
| 相对进度对齐 | 按恒定学习率阶段的相对进度比例（如 `70%–80%` 处）切入续训或退火，不照搬固定步数 | 消除不同语料与模型规模间的步数尺度差异 |

---

### 八、下游任务适配

#### 8.1 领域续训
将预训练模型适配到特定下游任务（多位点突变上位性、小分子配体结合、蛋白互作界面或构象系综）时，统一在恒定学习率阶段后段转入下游任务续训。先在小规模对照集上测出新任务配置的单位参数容量 $c_{\mathrm{task}}$ 和增量需求 $\Delta K_{\mathrm{task}}$，按式 (3) 检验现有容量 $c_{\mathrm{task}}P$ 是否足以覆盖净总需求，再决定是否增加专家参数。随后将原预训练任务与下游任务按比例混合，全程保留埋藏度和长程接触连续辅助头，使用约 `15%–25%` 的词元预算完成续训与退火，并监控留出集 $\Delta_{\mathrm{cal}} \le \Delta_{\mathrm{cal}}^*$。全量续训前先在合成数据集上确认续训优于从头训练且无耦合位点假阳性近零，再在中等规模自然子集上确认深层几何探针不退化。

#### 8.2 局域多体分解
多位点组合突变设计仅修改长度为 $\ell$ 的序列 $x$ 中的少数关键残基集合 $\mathcal{I}$（$|\mathcal{I}| = k \ll \ell$），其余背景序列 $x_{\setminus \mathcal{I}}$ 保持固定。标准并行掩码假定同一步被掩码的各个位点在给定背景时彼此条件独立，单步边际对数似然直接相加会使 $\mathcal{I}$ 内部的高阶非加性耦合恒等于零，而全序列均匀高比例扩散又将大量计算消耗在高噪声区，显著降低了单位参数容量 $c_{\mathrm{task}}$。

为此将随机掩码限制在低比例区间，随机抽取掩码个数 $m \sim \mathrm{Uniform}\{1, \dots, k\}$ 和子集 $\mathcal{I}_m \subseteq \mathcal{I}$，此时单步平均负对数似然的期望严格等于按全排列逐步去掩码的平均联合负对数似然 $L_{\mathrm{joint}}$ [28]。结合 $\mathcal{I}$ 全部掩码时的单步校准损失 $L_{\mathrm{add}}^{\mathrm{cal}}$，总可复用增益分解为一阶独立加和项与高阶多体上位性耦合项：

$$
L_{\mathrm{joint}} \;=\; \mathbb{E}_{m,\,\mathcal{I}_m}\!\left[\frac{1}{m}\sum_{i \in \mathcal{I}_m} -\log_2 p(x_i \mid x_{\setminus \mathcal{I}_m})\right], \qquad \underbrace{H_0 - L_{\mathrm{joint}}^{\mathrm{cal}}}_{\Delta h_{\mathrm{reuse}}} \;=\; \underbrace{(H_0 - L_{\mathrm{add}}^{\mathrm{cal}})}_{\Delta h_{\mathrm{add}}} \;+\; \underbrace{(L_{\mathrm{add}}^{\mathrm{cal}} - L_{\mathrm{joint}}^{\mathrm{cal}})}_{\Delta h_{\mathrm{epi}}} \tag{11}
$$

由于局部掩码比例很低，$c_{\mathrm{task}}$ 与原预训练模型相当，无需扩充主干参数。当遇到单步突变导致功能下降、多步协同突变才恢复高活性的符号上位性 [29] 时，先同时掩码整个集合 $\mathcal{I}$ 退回背景态 $x_{\setminus \mathcal{I}}$ 再逐步恢复目标组合，即可避开低活性中间态。

#### 8.3 多突变路径积分
多位点突变续训不增加主干参数，直接混合 `50%` 标准 `MLM-15%` 与 `50%` 式 (11) 低掩码局域条件分解。局域掩码比例控制在 $m / \ell \in (0, 0.15]$，其中一半步数在全序列随机抽取位点以学习远距变构耦合，另一半步数按三维空间邻域成簇抽取位点以强化催化口袋局部协同。

推理期比较野生型序列 $x^{\mathrm{WT}}$ 和 $k$ 位点突变体 $x^{\mathrm{mut}}$（差异位点集为 $\mathcal{I}, |\mathcal{I}| = k$）时，先将 $\mathcal{I}$ 全部掩码求得背景预测分布 $p(\cdot \mid x_{\setminus \mathcal{I}})$，再按各个位置预测香农熵从小到大确定唯一的去掩码顺序 $\pi = (\pi_1, \dots, \pi_k)$。由于去掩码顺序仅由背景态决定而不依赖待测突变体标签，模型在全部 $20^k$ 种突变组合上严格满足联合概率归一化。沿顺序 $\pi$ 逐步填入氨基酸并累加条件对数似然比得分 $\Lambda_{\pi}$：

$$
\Lambda_{\pi}(x^{\mathrm{mut}}) \;=\; \sum_{t=1}^{k} \left[\log p\bigl(x_{\pi_t}^{\mathrm{mut}} \;\big|\; x_{\setminus \mathcal{I}},\, x_{\pi_{<t}}^{\mathrm{mut}}\bigr) - \log p\bigl(x_{\pi_t}^{\mathrm{WT}} \;\big|\; x_{\setminus \mathcal{I}},\, x_{\pi_{<t}}^{\mathrm{WT}}\bigr)\right] \tag{12}
$$

对于二突变和三突变取全排列平均，对于四位点及以上突变取正反两条排列的对偶平均 $\Lambda = \frac{1}{2}(\Lambda_{\pi} + \Lambda_{\pi^{\mathrm{rev}}})$ 以消除一阶路径偏差。扫描饱和突变文库（如四位点 $20^4$ 组合）时利用共享去掩码前缀树复用前向计算。若突变位点占比超过序列全长的 `15%`，则按三维接触图将 $\mathcal{I}$ 划分为每块不超过 $0.12\,\ell$ 的空间局部子集分步计算，使每一步均保持在模型已校准的低掩码区间内。

#### 8.4 少样本活性外推
当首轮湿实验测出 `24–96` 个单突变或双突变活性样本后，固定续训后的主干网络权重，将总路径积分得分拆分为一阶单点加和项 $\Lambda_{\mathrm{add}}(x) = \sum_{i \in \mathcal{I}} \Lambda_{\{i\}}(x_i)$ 和多体上位性项 $\Lambda_{\mathrm{epi}}(x) = \Lambda(x) - \Lambda_{\mathrm{add}}(x)$。通过三参数单调 Sigmoid 链接函数 $g$ 拟合实验检测上下限与酶活非线性阈值，并在突变位点隐层差分特征上叠加高斯过程残差项 $f_{\mathrm{GP}}(x)$ 以输出预测不确定性 [30]：

$$
\hat{y}(x) \;=\; g\bigl(w_1 \Lambda_{\mathrm{add}}(x) + w_2 \Lambda_{\mathrm{epi}}(x) + f_{\mathrm{GP}}(x)\bigr) \tag{13}
$$

下一轮湿实验根据式 (13) 给出的后验均值和方差，按预期提升（EI）[31] 或上置信界（UCB）[32] 准则在候选库中筛选 `3–8` 位点高活性组合，避免在预测不确定性过高的区域选出假阳性突变体。

#### 8.5 基准评测
评测涵盖酶活多位点组合基准（ProteinGym [33] 酶活多突变集、`TrpB`、`TEM-1`、`FolA`、`His3`）、热力学折叠双突变循环（MegaScale 与 ProThermDB 的 $\Delta\Delta\Delta G$）以及由低阶向高阶外推的组合适应度地形（`GB1` $20^4$、`AAV2`、`GFP`）。分析双突变非加性残差时剔除单突变已触及失活检测下限的截断样本，同时对比线性加和 $\Lambda_{\mathrm{add}}$ 与单调变换加和 $g(\Lambda_{\mathrm{add}})$ 两个内部基线。所有外部对比模型严格按推理期输入的外部条件信息分组比较：

| 评测分组 | 推理输入条件 | 同条件对比模型 | 本方案做法 |
| :--- | :--- | :--- | :--- |
| 纯序列零样本 | 仅序列（$B_{\mathrm{ext}} = 0$） | `ESM-C`、`ESM-2` [34]、`AIDO.Protein-16B`、`Profluent E1`、`DPLM` | 低掩码混合续训，按式 (12) 路径积分打分 |
| 结构条件零样本 | 序列与三维结构（$B_{\mathrm{ext}} > 0$） | `ProSST`、`SaProt`、`ESM-3` [27]、`DPLM-2`、`ProteinMPNN` [26] | 连续 $SE(3)$ 几何输入，结合活性口袋路径积分 |
| 同源结构零样本 | 序列、结构与同源序列（$B_{\mathrm{ext}} > 0$） | `AIDO.Protein-RAG-16B`、`VenusREM`、`PoET-2`、`Profluent E1`、`GEMME` | 双向主干融合局部几何与同源序列上下文 |
| 少样本高阶外推 | `24–96` 条低阶实验标签 | `Kermut`、`ProteinNPT`、`ConFit`、`MULTI-evolve` | 拆分加和项与上位性项，按式 (13) 拟合与不确定性筛选 |

---

## 引申思考

### 连续规律空间
上篇的三项信息需求可进一步推广为连续积分表示。在总自由度为 $D$、先验熵为 $H_0$ 的观测语料中，记每比特独立编码在全样本上带来的平均边际熵降为 $\gamma$（$\gamma > 0$），落在 $[\gamma, \gamma + d\gamma]$ 内的最小描述长度为 $\rho(\gamma)\,d\gamma$ [5–7]。一比特编码在整份语料上累计消除 $D\gamma$ 比特不确定性，唯有收益大于编码成本（$\gamma > 1/D$，对应 Kolmogorov 结构函数的斜率分界 [35]）的部分能够缩短总描述长度。语料的可复用信息 $K_{\mathrm{reuse}}$ 与可迁移至同分布未见样本的期望熵降 $\Delta h_{\mathrm{reuse}}$ 由 $\rho(\gamma)$ 在可压缩区间的零阶矩和一阶矩给出：

$$
K_{\mathrm{reuse}} \;=\; \int_{1/D}^{\infty} \rho(\gamma)\,d\gamma, \qquad \Delta h_{\mathrm{reuse}} \;=\; \int_{1/D}^{\infty} \gamma\,\rho(\gamma)\,d\gamma \tag{14}
$$

总熵降受先验熵约束而恒有 $\Delta h_{\mathrm{reuse}} \le H_0$。在非参数分布中，语料规模 $D$ 扩大使下界 $1/D$ 下移，零阶矩 $K_{\mathrm{reuse}}$ 随长尾规律的纳入持续增长 [7]。而落在 $\gamma \le 1/D$ 区间的部分在整份语料上至多消除单条样本的不确定性，无法缩短总描述长度，表现为单样本残差 $K_{\mathrm{instance}}$。

### 经验缩放律的导出
当语料从固定的自然重尾分布中做被动独立同分布采样时，簇结构与总数据量 $D$ 不再相互独立。设第 $m$ 个潜在簇在真实分布中的出现概率服从 Zipf 幂律 $p_m \propto m^{-\zeta}$（$\zeta > 1$）[20]，被动采样规模扩大为 $D$ 时，各簇的期望样本数与越过压缩阈值的有效簇数（$\propto D^{1/\zeta}$）均由 $D$ 唯一决定。将式 (5) 在全簇样本数分布上求数学期望，等价于式 (14) 中 $\rho(\gamma)$ 在长尾服从幂律衰减 $\rho(\gamma) \propto \gamma^{-1-\beta}$（有效指数 $\beta = \alpha / \zeta \in (0, 1)$）。将其代入式 (14) 与无外部条件下的式 (3)，可得被动采样下的期望可复用需求与匹配参数规模：

$$
\mathbb{E}\bigl[K_{\mathrm{reuse}}(D)\bigr] \;=\; K_{\mathrm{global}} + \tilde{A}\,D^{\beta}, \qquad P^*(D) \;=\; \frac{\mathbb{E}\bigl[K_{\mathrm{reuse}}(D)\bigr]}{c} \;\propto\; D^{\beta} \tag{15}
$$

同时，式 (14) 一阶矩在数据截断下界 $\gamma < 1/D$ 与有限容量截断下界处的未覆盖长尾，分别给出随数据量按 $D^{-(1-\beta)}$ 衰减、随参数容量按 $(cP)^{-(1-\beta)/\beta}$ 衰减（$\beta \to 1^-$ 时退化为式 (9) 的对数形式）的预测损失余项。这表明，仅以总数据量 $D$ 表征规模的经验缩放律 [36]，是信息供需理论在固定重尾分布被动采样下的一维期望投影。一旦通过语料去重、簇均衡重采样、合成数据控温或领域筛选主动改变簇数与簇内样本数的配比，数据即脱离该被动采样轨迹，经验缩放律随之失效，必须回到显式区分簇结构与单位参数容量的供需平衡方程。

### 无簇语料的需求外推
自然语言、程序代码等数据缺乏蛋白质超家族那样的离散簇边界，强行人工聚类容易引入切分失真，此时可直接在式 (14) 的连续规律空间中按数据量 $D$ 均匀抽样外推全库需求。先对目标全库（总数据量为 $D_{\mathrm{full}}$）去重，再从中独立均匀抽取跨越数个数量级的子集 $D_1 < D_2 < \dots < D_k \ll D_{\mathrm{full}}$。各子集保持与全库一致的规律密度 $\rho(\gamma)$，子集扩大依次将截断下界 $1/D_i$ 推向长尾。在每个子集上用足容且校准的模型（满足 $cP_{\mathrm{probe}} > K_{\mathrm{reuse}}(D_i)$ 与 $\Delta_{\mathrm{cal}} \approx 0$，可由相邻两档模型规模读数收敛确认）按式 (6) 测定 $K_{\mathrm{reuse}}(D_i)$，拟合式 (15) 的幂函数（若双对数斜率随规模下弯则改用带饱和上界的截断幂函数），即可外推全库需求 $K_{\mathrm{reuse}}(D_{\mathrm{full}})$ 并代入式 (3) 确定匹配参数规模 $P^*$。此时同分布随机留出集虽不再单独拆分 $K_{\mathrm{global}}$ 与 $K_{\mathrm{cluster}}$，但仍可分离可复用增益 $\Delta h_{\mathrm{reuse}}$ 与单样本残差 $\Delta h_{\mathrm{instance}}$，足以确定参数规模并监控过拟合。

与按簇外推相比，两种方法适用条件不同。按 $D$ 均匀抽样无需离散簇划分且仍将需求与单位参数容量 $c$ 分离，但全库中仅重复数十次的长尾规律在小比例子集中期望出现不足一次，难以与单样本残差区分，跨数量级外推须依赖尾部分布与可观测频段保持平滑连续的假设 [37]。而在具有清晰簇边界的领域，开训前即可统计全库簇数与各簇样本数分布，按整簇抽样依次标定式 (5) 的指数 $\alpha$ 与单簇饱和度 $s(n)$，既避免长尾簇在小样本中被稀释，又能拆分全局与簇级需求以指导稠密主干和稀疏专家的参数配比。

### 模型后训练

#### 增量规律续训
设预训练模型参数量为 $P$，已存储基础规律 $K_{\mathrm{base}}$。在转向包含新增领域规律或新模态耦合的下游任务（增量可复用需求 $\Delta K_{\mathrm{task}} > 0$）时，设下游任务推理期的外部条件信息为 $B_{\mathrm{ext}}^{\mathrm{task}}$，新训练配置的单位参数容量为 $c_{\mathrm{task}}$。由式 (3) 可得需要额外增加的参数量 $\Delta P^*$：

$$
\Delta P^* \;=\; \frac{\big[\,K_{\mathrm{base}} + \Delta K_{\mathrm{task}} - B_{\mathrm{ext}}^{\mathrm{task}} - c_{\mathrm{task}}\,P\,\big]_+}{c_{\mathrm{task}}} \tag{16}
$$

只要 $c_{\mathrm{task}} P$ 足以覆盖净总需求，即有 $\Delta P^* = 0$，直接在原主干网络上续训即可。若新任务训练的单位参数容量明显小于原预训练配置（$c_{\mathrm{task}} < c_{\mathrm{base}}$），完全替换原训练方式会使模型有效容量上限降至 $c_{\mathrm{task}}P$，导致预训练原有的细粒度规律被遗忘，此时应按比例混合原预训练任务与新任务。

#### 容量定向重分配
后训练固定参数量、仅在特定任务或少数目标簇上更新权重时，有效容量 $cP$ 发生跨簇重分配。预训练之所以能在共享主干中维持全局规律 $K_{\mathrm{global}}$，依赖于大量异源簇梯度相互抵消各自的局部偏置。后训练聚焦于单一目标任务后，异源簇的抵消梯度消失，有限容量按两步发生转移：模型首先覆盖与当前任务无关的其他簇规律，将容量集中用于强化目标簇规律，若继续无约束地深度更新，目标簇的局部偏置会进一步写入共享主干并侵蚀 $K_{\mathrm{global}}$，甚至硬记单样本残差推高 $\Delta_{\mathrm{cal}}$。因此，要在强化专门能力的同时保住通用泛化能力，需新增独立专家参数承载目标簇增量，或在后训练中混合跨簇预训练数据以维持抵消梯度。

#### 输出分布重加权
对于几乎不引入新领域规律（$\Delta K_{\mathrm{task}} \approx 0$）的监督微调与偏好强化学习，其主要作用是对预训练习得的分布做低复杂度重加权，将概率质量集中到高回报或符合偏好的输出子集。由于分布重加权本身的描述长度远小于基础规律 $K_{\mathrm{base}}$，低秩参数更新（如 LoRA [38]）即足以提供所需容量。反之，无约束的奖励过度优化 [39] 会侵蚀全局规律并推高 $\Delta_{\mathrm{cal}}$，造成输出分布多样性下降，表现为单次贪心解码得分上升但多次采样趋于雷同。强化学习中的 KL 散度正则项正是约束模型不偏离 $K_{\mathrm{base}}$ 并抑制 $\Delta_{\mathrm{cal}}$ 升高的稳定项。实验中可通过追踪未见折叠集全局增益 $\Delta h_{\mathrm{global}}$、目标簇与非目标已见簇增益及 $\Delta_{\mathrm{cal}}$ 的轨迹直接检验这一容量转移过程。

### 推理期计算

#### 逐步条件降熵
在固定模型参数量 $P$ 的前提下，一步前向预测往往因并行条件独立假设忽略了输出位点间的耦合互信息，或因固定深度的网络难以直接对指数级潜在中间路径做边缘化求和 [40]，而留下较高的预测条件熵。思维链 [41]、权重共享循环迭代或多步条件去掩码针对当前单条待测样本，通过逐步生成中间状态并加入已知上下文，按条件熵链式递减律 [1,8] 将一步高熵边缘预测拆解为多步已校准的低熵条件预测，在不增大静态记忆上限 $c_{\infty}P$ 的前提下分步降低单条样本的预测熵。若权重 $cP$ 中并未编码对应领域的规律且无外部信息输入，多步生成虽仍能降低模型自身输出分布的熵，却无法降低相对真实分布的交叉熵，从而产生高置信度的错误预测。

#### 外部检索
推理期检索外部文献、调用物理模拟程序或读取同簇参考样本与几何结构，可在不改动模型权重的前提下提供外部条件信息 $B_{\mathrm{ext}}$，直接降低参数需承担的预测不确定性，弥补有限参数未能存储的长尾簇规律。

#### 候选采样筛选
从模型采样 $n$ 个候选解并由评估器挑选最优解，至多可提供 $\log_2 n$ 比特的选择信息，初期收益随 $\ln n$ 对数增长。一旦 $\log_2 n$ 超过评估器自身的分辨精度上限，继续扩大采样规模将选出放大评估器误差的假阳性样本，导致真实性能先升后降 [39]。此外，由数据处理不等式 [8] 可知，若推理期不引入外部信息（$B_{\mathrm{ext}} = 0$），仅靠内部多步推演和重复采样无法产生参数 $cP$ 中未编码的领域知识，在已编码簇与未编码未知簇上对比多步推演和采样重排规模即可直接验证这一计算边界。

---

## 参考文献

1. Shannon, C. E. A mathematical theory of communication. *Bell Syst. Tech. J.* **27**, 379–423 (1948).
2. Solomonoff, R. J. A formal theory of inductive inference. Part I. *Inf. Control* **7**, 1–22 (1964).
3. Legg, S. & Hutter, M. Universal intelligence: a definition of machine intelligence. *Minds Mach.* **17**, 391–444 (2007).
4. Delétang, G. et al. Language modeling is compression. *ICLR* (2024).
5. Kolmogorov, A. N. Three approaches to the quantitative definition of information. *Probl. Inf. Transm.* **1**, 1–7 (1965).
6. Rissanen, J. Modeling by shortest data description. *Automatica* **14**, 465–471 (1978).
7. Bialek, W., Nemenman, I. & Tishby, N. Predictability, complexity, and learning. *Neural Comput.* **13**, 2409–2463 (2001).
8. Cover, T. M. & Thomas, J. A. *Elements of Information Theory* 2nd edn (Wiley, 2006).
9. Shannon, C. E. Coding theorems for a discrete source with a fidelity criterion. *IRE Nat. Conv. Rec.* **7**, 142–163 (1959).
10. Gardner, E. The space of interactions in neural network models. *J. Phys. A* **21**, 257–270 (1988).
11. Allen-Zhu, Z. & Li, Y. Physics of language models: Part 3.3, knowledge capacity scaling laws. *ICLR* (2025).
12. Morris, J. X. et al. How much can language models memorize? *ICML* **306**, 90392–90411 (2026).
13. Broderick, T., Jordan, M. I. & Pitman, J. Beta processes, stick-breaking and power laws. *Bayesian Anal.* **7**, 439–476 (2012).
14. Clarke, B. S. & Barron, A. R. Information-theoretic asymptotics of Bayes methods. *IEEE Trans. Inf. Theory* **36**, 453–471 (1990).
15. Dawid, A. P. Present position and potential developments: some personal views, statistical theory, the prequential approach. *J. R. Stat. Soc. A* **147**, 278–292 (1984).
16. Rissanen, J. Universal coding, information, prediction, and estimation. *IEEE Trans. Inf. Theory* **30**, 629–636 (1984).
17. Blier, L. & Ollivier, Y. The description length of deep learning models. *NeurIPS* **31**, 2216–2226 (2018).
18. Seung, H. S., Sompolinsky, H. & Tishby, N. Statistical mechanics of learning from examples. *Phys. Rev. A* **45**, 6056–6091 (1992).
19. Arpit, D. et al. A closer look at memorization in deep networks. *ICML* **70**, 233–242 (2017).
20. Zipf, G. K. *Human Behavior and the Principle of Least Effort* (Addison-Wesley, 1949).
21. Michaud, E. J., Liu, Z., Girit, U. & Tegmark, M. The quantization model of neural scaling. *NeurIPS* **36**, 28699–28722 (2023).
22. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. On calibration of modern neural networks. *ICML* **70**, 1321–1330 (2017).
23. Amari, S. *Information Geometry and Its Applications* (Springer, 2016).
24. Yang, Z., Dai, Z., Salakhutdinov, R. & Cohen, W. W. Breaking the softmax bottleneck: a high-rank RNN language model. *ICLR* (2018).
25. Jumper, J. et al. Highly accurate protein structure prediction with AlphaFold. *Nature* **596**, 583–589 (2021).
26. Dauparas, J. et al. Robust deep learning–based protein sequence design using ProteinMPNN. *Science* **378**, 49–56 (2022).
27. Hayes, T. et al. Simulating 500 million years of evolution with a language model. *Science* **387**, 850–858 (2025).
28. Uria, B., Murray, I. & Larochelle, H. A deep and tractable density estimator. *ICML* **32**, 467–475 (2014).
29. Weinreich, D. M., Watson, R. A. & Chao, L. Perspective: sign epistasis and genetic constraint on evolutionary trajectories. *Evolution* **59**, 1165–1174 (2005).
30. Rasmussen, C. E. & Williams, C. K. I. *Gaussian Processes for Machine Learning* (MIT Press, 2006).
31. Jones, D. R., Schonlau, M. & Welch, W. J. Efficient global optimization of expensive black-box functions. *J. Glob. Optim.* **13**, 455–492 (1998).
32. Srinivas, N., Krause, A., Kakade, S. M. & Seeger, M. Information-theoretic regret bounds for Gaussian process optimization in the bandit setting. *IEEE Trans. Inf. Theory* **58**, 3250–3265 (2012).
33. Notin, P. et al. ProteinGym: large-scale benchmarks for protein fitness prediction and design. *NeurIPS* **36**, 64331–64379 (2023).
34. Lin, Z. et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science* **379**, 1123–1130 (2023).
35. Vereshchagin, N. K. & Vitányi, P. M. B. Kolmogorov's structure functions and model selection. *IEEE Trans. Inf. Theory* **50**, 3265–3290 (2004).
36. Hoffmann, J. et al. Training compute-optimal large language models. *NeurIPS* **35**, 30016–30030 (2022).
37. Orlitsky, A., Suresh, A. T. & Wu, Y. Optimal prediction of the number of unseen species. *Proc. Natl Acad. Sci. USA* **113**, 13283–13288 (2016).
38. Hu, E. J. et al. LoRA: low-rank adaptation of large language models. *ICLR* (2022).
39. Gao, L., Schulman, J. & Hilton, J. Scaling laws for reward model overoptimization. *ICML* **202**, 10835–10866 (2023).
40. Xu, Y., Zhao, S., Song, J., Stewart, R. & Ermon, S. A theory of usable information under computational constraints. *ICLR* (2020).
41. Wei, J. et al. Chain-of-thought prompting elicits reasoning in large language models. *NeurIPS* **35**, 24824–24837 (2022).
