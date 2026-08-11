---
updated: 2026-08-03
status: active
scope: C16-A 的 G4 方法合同、监督账本、模型接口、基线和退出规则
out-of-scope: 未运行结果、具体 GPU 作业、最终超参数与论文性能声明
---

# C16-A：Theme-Conditioned Event-Set Video-LLM STAD

## 1. G4 裁决

2026-08-03 用户批准：

- **C16-A**：唯一主路线；
- **C16-B**：强基线，并在 A 的核心门禁失败时作为模块化 fallback；
- **C16-C**：辅助开放描述输出，不参与主检测分数，也不作为首篇论文 dominant task。

项目裁决为 `G4_PASS_C16_A`。该裁决冻结科学路线与方法边界，不等于已经证明
方法有效，也不自动授权 GPU inference/training、访问 held-out test 或报告 efficacy。

## 2. 精确任务合同

### 2.1 推理输入

主设置只允许：

1. 原始视频 `V`；
2. 一条粗场景/theme 文本 `q_theme`，例如 “a basketball game”；
3. 一个冻结、类别无关的外部 person detector/tracker 所产生的候选 tracks；
4. benchmark action ontology 仅供最终语义检索/adapter 使用。

禁止把以下信息作为逐视频输入：

- 需要寻找的动作 query；
- 该视频实际包含的 action-class list；
- GT actor、box、tube、span、instance count 或动作状态；
- 从 held-out validation/test 标注派生的 prompt 或候选列表。

ontology 是固定输出词表，不得通过逐类问答或逐类 grounding 枚举来替代自主事件
发现。开放描述先于 ontology retrieval 产生；retrieval 不得修改已预测的 actor、tube、
span 或 cardinality。

### 2.2 主输出

每个时间窗口产生 `K` 个 learned event slots，最终经跨窗口 memory 合并为未知基数集合：

```text
event e_k = {
  p_exist / p_null,
  actor_track_distribution,
  interval_distribution,
  atomic_tube_control_boxes,
  semantic_embedding,
  canonical_action_distribution,
  optional_open_description,
  status ∈ {happened, attempted, incomplete, absent},
  confidence,
  evidence_pointers
}
```

主论文输出是 MultiSports-compatible class-scored actor tubes/frame detections。自由文本
描述只属于 C16-C auxiliary channel。

## 3. 监督账本

| 信息源 | C16-A 主训练可见性 | 用途与披露 |
|---|---|---|
| MultiSports train videos | 可见 | 目标域无标签视频 |
| sport/coarse-theme metadata | 可见 | 唯一目标域人工语义条件 |
| train action classes/list | **不可见** | 不进入 loss、prompt、采样或伪标签筛选 |
| train GT boxes/tubes/spans/instance IDs | **不可见于训练** | 只在隔离的 train-derived diagnostic split 上评测 gate；禁止梯度与 model selection 泄漏 |
| official validation GT | **不可见于训练** | 仅在方法/阈值冻结后做 controlled validation |
| held-out test | **不可访问** | 除非未来获得独立明确授权 |
| frozen generic person detector/tracker | 可见 | external spatial supervision；所有 A/B baseline 共享 exact tracks |
| pretrained Qwen3-VL weights | 可见 | pretrained video-language prior；不得称“从零无监督” |
| benchmark ontology text | 可见但受限 | 仅共享 semantic embedding/retrieval；禁止 per-class query enumeration |
| 自动 pseudo descriptions/events | 可见 | 由同一模型的冻结/EMA snapshot 生成并留 provenance；不是外部教师蒸馏 |
| actor/time/near-action counterfactuals | 可见 | 自动构造的可验证弱监督，不引入人工 tube/action label |

合法主设置名称：

> **coarse-theme-only target supervision with pretrained Video-LLM priors and
> external class-agnostic spatial tracks**

不得称为 pixels-to-tubes fully unsupervised STAD。

## 4. 模型结构

### 4.1 Video-LLM 主干

- 首选 family：`Qwen/Qwen3-VL-8B-Instruct`；实现依据为
  [Qwen3-VL 官方仓库](https://github.com/QwenLM/Qwen3-VL)，exact revision/hash 仍须在 R052 前冻结；
- 使用官方 video processor、显式 frame timestamps 与受控 video-token budget；
- v0 使用 LoRA/adapter 和新增 event-token embeddings，不全量微调；
- `vLLM` serving engine 只可作为部署工具，不是科学贡献。

若环境审计发现该 exact checkpoint/Transformers revision 无法稳定返回所需 hidden
states，允许切换到同 family 的 4B/8B checkpoint，但必须在任何 efficacy run 前重新
冻结 revision/hash；不得因结果差而事后换模型。

### 4.2 Learned event tokens

在常规 Qwen chat/video token 序列中加入 `K` 个不同的 special tokens：
`<|event_00|> ... <|event_K-1|>`。直接读取这些 token 的最后层 hidden states `h_k`，
避免依赖未验证的任意 `inputs_embeds` 注入。必须通过 structural smoke 证明：

- 每个 event token 都位于正确样本和视频之后；
- padding/chunking 不改变 hidden-state 索引；
- event embeddings 和许可 LoRA 参数获得非零、有限梯度；
- 移除视频或打乱时间戳会改变 event states。

### 4.3 Actor-conditioned evidence

冻结 detector/tracker 产生 `M` 条 class-agnostic person tracks。对 Qwen visual tokens
或同一冻结 visual feature map 做 track-aligned ROI pooling，得到 track descriptors
`a_m(t)`。event state 通过小型 cross-attention/相似度头产生：

```text
p(actor=m | e_k),  m ∈ {1...M, null_actor}
```

所有方法共享 tracks，主 claim 不包括 person detection/tracking improvement。

### 4.4 Interval-native 时间块

每个 event slot 一次预测合法的 `(center, duration)` 或等价 triangular `(start,end)`
联合分布；无效 `end < start` 组合在参数化层面不可产生。时间坐标映射到原视频绝对
timestamp，并保留 chunk origin、sampling FPS 和 validity mask。

### 4.5 Atomic tube geometry

每个 slot 一次输出 `L` 个时间控制点的完整 box block：

```text
[(t_l, x1_l, y1_l, x2_l, y2_l)]_{l=1..L}
```

而不是逐坐标自回归文本。控制点以所选 external track 为 anchor，预测选择概率和
可选 residual；v0 的 pseudo geometry supervision 只来自冻结 tracks。adapter 在
interval 内确定性插值，interval 外不输出 box。

### 4.6 语义、动作状态与拒识

`h_k` 产生 semantic embedding、短开放描述和四态 status。canonical action score
来自 event embedding 与冻结 ontology text embeddings 的共享检索，不逐类调用模型。

near-action training 必须显式区分：

- `happened/completed`；
- `attempted`；
- `incomplete/failed`；
- `absent`。

actor erasure、wrong-actor swap、time shift/shuffle、关键接触/结果窗口 removal 构成
counterfactual weak evidence。没有可观察完成证据时，`attempted/incomplete/absent`
必须能压低 official completed-action score。

### 4.7 跨窗口事件记忆

memory 是 latent event evidence accumulator，不是 BRACE public commitment controller。
每个窗口的 slots 按 actor、时间重叠和语义相似度与 memory slots 匹配；匹配后更新：

- actor posterior；
- span/tube posterior；
- semantic/status posterior；
- positive/negative evidence pointers；
- existence/null confidence。

后续证据可把 `attempted` 修订为 `happened`，也可把场景先验导致的候选修订为
`absent`。最终离线 STAD 输出只由处理完整视频后的 memory 产生，不声称在线/causal。

## 5. 训练目标

总目标为：

```text
L = λset Lset + λactor Lactor + λtime Linterval + λtube Ltube
  + λsem Lsemantic + λcf Lcounterfactual + λmem Lmemory + λnull Lnull
```

### Stage S0 — Structural smoke

只验证视频 decode/timestamps、event hidden states、track alignment、合法 interval、box
geometry、null path、determinism 和梯度；不产生 efficacy 数字。

### Stage S1 — Anonymous actor-event discovery

使用 track temporal change、跨增强一致性、coverage/diversity、boundary completeness、
slot repulsion 和 null/cardinality prior，学习不依赖动作 query 的 actor-event proposals。

### Stage S2 — Video-LLM semantic bootstrapping

同一 pretrained Video-LLM 对稳定 proposals 生成候选描述；冻结或 EMA snapshot 只做
self-training proposal，所有文本和生成配置留 hash/provenance。通过 event-video-text
cycle consistency、ontology margin 与跨增强一致性更新 semantic path。禁止外部教师
logits/CoT 蒸馏。

### Stage S3 — Counterfactual verification

对 actor/time/status counterfactual pairs 优化排序与拒识；reward/loss 必须由同一视频、
已记录的 intervention 和结构化输出计算，禁止不可复算的外部 LLM judge。

### Stage S4 — Cross-window memory

训练同一事件跨 overlap windows 的匹配、一致性和 evidence accumulation；同时用 null
和 duplicate penalties 防止 memory 无限复制事件。

## 6. 确定性 STAD adapter

对事件 `e_k` 和 ontology class `c`：

```text
score(k,c) = p_exist(k)
           × p_status(k, happened)
           × softmax(sim(z_k, text_c) / τ)
```

actor、interval 和 tube 由同一 slot 产生。跨窗口 merge、score threshold、ontology
template、temperature 和 NMS/set merge 必须在 official validation 前冻结。adapter
不得使用 GT count、GT class list 或 LLM judge。

CPU scaffold 的 frame row `[video_index, frame_index, class_id, score, x1, y1, x2, y2]`
与 per-class video record `[video_id, score, tube(T×5)]` 直接依据 pinned
[MultiSports evaluator](https://github.com/MCG-NJU/MultiSports/blob/a29e291c6000d0491eef539b346dc59e1a402eda/evaluate_multisports.py)；
但 official pickle/evaluator round-trip 仍必须在 R0B-02/R018 门禁后完成。

## 7. 固定对照

### C16-B — 强基线/fallback

同一 videos、themes、tracks、ontology 和 compute ceiling：先用 TCAM/POTLoc-style
anonymous discovery 产生 proposals，再用同一 Qwen3-VL family 命名、验证和拒识。
它隔离 proposal 与 semantics，是 A 必须击败的最强可解释 baseline。

### Query-bank grounding baseline

对 benchmark ontology 逐类运行 query-conditioned grounding，匹配相同总视频 token/
forward budget。它不是本项目输入合同，但可检验 A 的自主集合生成是否只是在隐式枚举
queries。

### Supervised ceiling

使用官方 full-supervision STAD/OV-STAD 作为上界参考；由于监督不同，不得作为 matched
weak-supervision gain baseline，也不得把差距解释成模型机制失败的唯一证据。

### C16-C — 辅助输出

只从 A 已接受的 event slots 生成开放描述；不得反向改写 primary detection scores。
在没有可靠 tube-caption GT 时只做明确标注的 qualitative/secondary analysis。

## 8. 五项最小可证伪门禁

数值 MDE 在 `baseline-only` train-derived diagnostic replay 后、训练 A 之前冻结；不得
看 A 的结果再改阈值。

1. **Autonomous discovery**：matched proposal/forward budget 下，A 的 class-agnostic
   actor-event recall 必须超过 random/uniform、B 和 query-bank 的最佳公平对照；否则
   统一 event-set 主张停止。
2. **Native language necessity**：random IDs、shuffled ontology、language bypass/freeze
   必须显著损害 semantic/status 或 official diagnostic AP；否则删除 Video-LLM
   mechanism claim。
3. **Near-action/status evidence**：counterfactual module 必须降低 wrong-actor、wrong-time
   和 attempted/incomplete-as-completed false positives，且不能只改善文字回答。
4. **Structured geometry**：interval-native + atomic tube block 必须主要改善 boundary、
   high-IoU tube localization 或合法性，而非只增加分类分数。
5. **Set/memory necessity**：相对 sequential caption/query generation，必须降低
   duplicate/count/fragment error，并证明跨窗口 memory 的 semantic revision 有效。

任一核心门禁失败都保留负结果。Discovery 或 language necessity 失败时 A 终止并回退
B；geometry/memory 失败时删除对应模块与 supporting claim，而不是继续堆复杂度。

## 9. 论文 claim 边界

### Primary claim（待实验）

null-aware event-set generation 与 actor/time/status counterfactual weak evidence 能在
没有逐动作 query 的条件下，自主发现并联合绑定 actor、tube、span 和动作语义。

### Supporting claim（待实验）

interval-native/atomic geometry 与跨窗口 event memory 能提高完整定位、拒识和语义
累积，而不依赖公开输出 revision。

### 必须排除的 anti-claims

- 收益只是更大的 Qwen backbone；
- 收益来自逐类 query enumeration 或 target action labels；
- 收益只是 external tracker recall；
- 语言层被旁路，实际只是 vision encoder + 普通 heads；
- free description/LLM judge 被误作 STAD 性能；
- TimePLE、LocateAnything 或 Fine-R1 部件本身被冒充为创新。

## 10. 冻结项与下一阶段

G4 已冻结：任务输入、监督边界、A/B/C 身份、Video-LLM family、event schema、external
tracks 披露、五项 gate、official adapter 终点和退出规则。

在 G5 structural smoke 前仍可由 training-only evidence 固定：`K`、window/stride、`L`、
LoRA target modules、loss weights、optimizer 和 token budget。任何这些值一经进入 efficacy
pilot 必须 config/hash 固定。

R051 已完成本地 G5 CPU scaffold：事件合同、监督/label firewall、tube interpolation、
确定性 frame/tube adapter 及 19 个 targeted unit tests 均通过。它只镜像 pinned evaluator
的 row shapes，不替代 R0B-02 后的官方 pickle/evaluator round-trip。任何 GPU structural
smoke、inference/training、完整 validation 或 held-out test 访问仍需单独授权，并受
R0B-02/R018 fail-closed gate 约束。
