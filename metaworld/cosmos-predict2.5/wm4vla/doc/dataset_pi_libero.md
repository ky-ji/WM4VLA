# physical-intelligence/libero 数据集说明

本文档说明本地 `physical-intelligence/libero` 数据集的真实结构，并对比它与 `lerobot/lerobot--libero_10_image@v2.0` 的区别。

## 结论先看

`physical-intelligence/libero` 不是 `lerobot--libero_10_image@v2.0` 的同名拷贝，而是更大的上游合并集。

- `physical-intelligence/libero`:
  - `40` 个任务
  - `1693` 个 episode
  - `273465` 帧
  - `2` 个 chunk
  - parquet 列名是平铺风格：`image`、`wrist_image`、`state`、`actions`
- `lerobot/lerobot--libero_10_image@v2.0`:
  - `10` 个任务
  - `379` 个 episode
  - `101469` 帧
  - `1` 个 chunk
  - parquet 列名是 LeRobot v2 风格：`observation.images.image`、`observation.images.wrist_image`、`observation.state`、`action`

本地核对结果表明，`lerobot--libero_10_image@v2.0` 正好等于 `physical-intelligence/libero` 的前 `10` 个任务子集：

- 任务集合一致
- episode 数一致：`379`
- frame 数一致：`101469`

因此两者最主要的区别不是“同一任务的不同重采样”，而是：

1. `physical-intelligence/libero` 覆盖 `40` 个任务，是更完整的合并数据集。
2. `lerobot--libero_10_image@v2.0` 只保留其中 `10` 个任务，是当前 `wm4vla` 实际训练使用的子集。
3. 两者 parquet schema 不同，当前仓库 loader 直接兼容的是后者，不是前者。

## 数据来源概览

`physical-intelligence/libero/README.md` 说明该数据集：

- 由 LeRobot 工具链生成
- 合并了四个 LIBERO 子数据集：`Libero-Spatial`、`Libero-Object`、`Libero-Goal`、`Libero-10`
- 原始来源指向 `openvla/modified_libero_rlds`

从本地 `meta/info.json` 可读到以下关键统计：

```json
{
  "codebase_version": "v2.0",
  "robot_type": "panda",
  "total_episodes": 1693,
  "total_frames": 273465,
  "total_tasks": 40,
  "total_chunks": 2,
  "fps": 10
}
```

额外用 `meta/episodes.jsonl` 统计得到：

- episode 长度最短 `75`
- episode 长度最长 `505`
- 平均长度约 `161.53` 帧
- 每个任务的 episode 数范围约 `29` 到 `50`

## 目录结构

本地目录结构如下：

```text
physical-intelligence/libero/
  README.md
  one_shot.csv
  two_shot.csv
  five_shot.csv
  ten_shot.csv
  data/
    chunk-000/
      episode_000000.parquet
      ...
    chunk-001/
      episode_001000.parquet
      ...
  meta/
    episodes.jsonl
    info.json
    stats.json
    task_index_to_str.json
    tasks.jsonl
    t5_embeddings.pkl
```

其中：

- `data/chunk-*/episode_*.parquet` 是逐 episode 存储的主数据
- `meta/tasks.jsonl` 定义 `task_index -> task string`
- `meta/task_index_to_str.json` 是同一映射的 JSON 版
- `meta/episodes.jsonl` 提供每个 episode 的任务文本和长度
- `meta/stats.json` 提供图像、状态、动作的统计量
- `meta/t5_embeddings.pkl` 是预计算文本嵌入
- `*_shot.csv` 提供 few-shot episode 索引子集

## parquet 结构

`physical-intelligence/libero` 的单个 parquet 文件对应一个完整 episode。以 `data/chunk-000/episode_000000.parquet` 为例，列为：

- `image`
- `wrist_image`
- `state`
- `actions`
- `timestamp`
- `frame_index`
- `episode_index`
- `index`
- `task_index`

首行记录的实际类型如下：

- `image`: `dict`，键为 `bytes` 和 `path`
- `wrist_image`: `dict`，键为 `bytes` 和 `path`
- `state`: `float32[8]`
- `actions`: `float32[7]`
- `timestamp`: `float32`
- `frame_index`: `int64`
- `episode_index`: `int64`
- `index`: `int64`
- `task_index`: `int64`

这说明它虽然也是 parquet episode 格式，但字段命名并不完全遵循当前 `wm4vla` loader 所使用的 LeRobot v2 命名约定。

## 关键特征字段

`meta/info.json` 中声明的特征如下：

- `image`: `256 x 256 x 3`
- `wrist_image`: `256 x 256 x 3`
- `state`: `float32[8]`
- `actions`: `float32[7]`
- `timestamp`: `float32[1]`
- `frame_index`: `int64[1]`
- `episode_index`: `int64[1]`
- `index`: `int64[1]`
- `task_index`: `int64[1]`

与当前训练路径相比，最重要的命名差异是：

- `image` 对应 `observation.images.image`
- `wrist_image` 对应 `observation.images.wrist_image`
- `state` 对应 `observation.state`
- `actions` 对应 `action`

也就是说，语义基本相同，但列名不兼容。

## 任务元数据

任务定义在 `meta/tasks.jsonl` 和 `meta/task_index_to_str.json` 中，共 `40` 个任务。

- `task_index 0..9` 是当前 `lerobot--libero_10_image@v2.0` 使用的那 `10` 个任务
- `task_index 10..39` 只存在于 `physical-intelligence/libero`

README 说明这 `40` 个任务来自四个 LIBERO 子数据集的合并；但本地 `meta` 文件并没有显式给出“每个 task 属于哪个子 benchmark”的单独字段，因此如果需要按 `Spatial/Object/Goal/10` 精确拆分，还需要额外映射规则。

## few-shot 子集

根目录下有四个 CSV：

- `one_shot.csv`: `40` 个 episode 索引
- `two_shot.csv`: `80` 个 episode 索引
- `five_shot.csv`: `200` 个 episode 索引
- `ten_shot.csv`: `400` 个 episode 索引

按文件名和条目数可推断，这些文件分别提供每任务 `1/2/5/10` 个 episode 的 few-shot 选择列表。CSV 内容是逗号分隔的 `episode_index`。

## 统计量

`meta/stats.json` 提供了标准化可用的统计量：

- `image` / `wrist_image` 的 `mean`、`std`、`min`、`max`
- `state` 的逐维 `mean`、`std`、`min`、`max`
- `actions` 的逐维 `mean`、`std`、`min`、`max`
- `timestamp`、`frame_index` 等标量列的统计量

可直接用于：

- 图像归一化
- 状态/动作标准化
- 检查 action 范围是否已在预期区间内

从本地统计可见，`actions` 的前三维位置增量范围约在 `[-0.9375, 0.9375]`，最后一维 gripper 范围为 `[-1, 1]`。

## 与当前 wm4vla 代码的关系

当前仓库真正使用的数据读取器是 [dataset_lerobot_libero.py](../datasets/dataset_lerobot_libero.py)，它期望的列名是：

- `observation.images.image`
- `observation.images.wrist_image`
- `observation.state`
- `action`

而 [dataset_libero.py](../../cosmos_predict2/_src/predict2/action/datasets/dataset_libero.py) 已经只是 legacy stub，不再支持旧的 `physical-intelligence/libero` 路径。

因此如果要直接训练 `physical-intelligence/libero`，至少需要做一层字段适配：

1. `image -> observation.images.image`
2. `wrist_image -> observation.images.wrist_image`
3. `state -> observation.state`
4. `actions -> action`

## 实践建议

如果目标是复用当前 `wm4vla` world model 训练代码：

- 优先使用 `lerobot/lerobot--libero_10_image@v2.0`
- 因为它已经与现有 loader 对齐

如果目标是扩展到 `40` 个任务：

- 可以把 `physical-intelligence/libero` 视为更完整的上游数据源
- 但需要补一个兼容当前训练接口的 adapter 或离线重命名转换脚本
- few-shot 实验可以直接利用根目录的 `*_shot.csv`
