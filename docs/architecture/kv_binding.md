# KV Binding 分层

本文说明进程内 KV binding 的职责边界，以及新增引擎、索引或 value store 时如何避免修改 Python 适配层。

## 目标

KV binding 只负责框架边界上的类型转换，不负责表语义和存储语义。新的性能优化应落在 `BaseKV`、`Index`、`ValueStore` 或 `IndexedEmbeddingTable`，而不是 `src/python/bindings`。

## 分层

```text
Python / numpy / torch
        |
  src/python/bindings          pybind11、GIL、numpy <-> 裸指针、异常翻译
        |
  IndexedEmbeddingTable        stable row id、行布局、missing、SGD/AdamW、checkpoint
        |
  BaseKV / KVEngineComposite   key -> bytes、direct row、range read、bulk publish
        |
  Index / ValueStore / IO      具体索引、DRAM/SSD/tiered、allocator、IO backend
```

依赖方向只能向下。`BaseKV` 不应知道 embedding 的行格式，binding 不应知道 row id 分配、optimizer slot 或 checkpoint 文件布局。

## 职责表

| 层 | 负责 | 不负责 |
|----|------|--------|
| `src/python/bindings` | pybind11 类注册、numpy 参数校验、GIL 释放、profile dict | 行分配、缺失行策略、优化器数学、checkpoint 格式 |
| `src/storage/embedding_table` | `[int64 row_id \| float embedding]` 行布局、stable row id、free list、missing、SGD/AdamW、checkpoint | Python 类型、具体 index/value store |
| `src/storage/kv_engine` | `BaseKV` 通用 KV 语义、引擎工厂、`BulkLoadFixedRows` | embedding 行含义 |
| `src/storage/index` / `value_store` / `io_backend` | 索引、值存储、分配器和 IO | 训练语义 |

## 配置注入

`LocalIndexedKV` 保留原来的参数式构造，同时支持直接传入完整的 KV engine 配置：

```python
import json
import _recstore_kv

config = {
    "engine_type": "KVEngineComposite",
    "capacity": 1_000_000,
    "index": {"type": "DRAM_PET_HASH", "prefetch_distance": 1},
    "value": {
        "type": "DRAM_VALUE_STORE",
        "path": "/dev/shm/recstore_kv/value",
        "default_value_size_hint": _recstore_kv.indexed_row_bytes(dim),
        "dram_allocator": {
            "type": "CONCURRENT_SLAB_MEMORY_POOL",
            "capacity_bytes": 512_000_000,
        },
    },
}

table = _recstore_kv.LocalIndexedKV(
    json.dumps(config),
    capacity=1_000_000,
    embedding_dim=dim,
    num_threads=8,
)
```

`default_value_size_hint` 必须等于 `_recstore_kv.indexed_row_bytes(embedding_dim)`。不一致会在构造时直接报错，避免按错误宽度读写行。`capacity` 若同时出现在配置和参数中，两者必须一致。

## 新增后端

新增 index、value store 或 engine 时：

1. 在对应工厂注册实现。
2. 实现 `BaseKV` 的通用接口。需要 bulk 写入时实现 `BulkLoadFixedRows`；不实现会返回 `false`，由调用方报错。
3. 用 `base::BuildKVEngine(config)` 构造引擎。
4. 跑 `test_indexed_embedding_table`，确认表语义不依赖具体引擎。

`IndexedEmbeddingTable` 和 `src/python/bindings` 不需要修改。除非新增的是框架适配能力（例如新的 dtype 或新的 Python API），否则 binding 的 diff 应为零。

## 通用接口

`BaseKV` 只保留与行含义无关的能力：

- `BatchGetDirectFixedRows`：按 `row_bytes` 返回只读行视图。
- `BatchGetFlatRange` / `BatchGetFlatRangeWithMissing`：按范围读取并报告缺失。
- `BulkLoadFixedRows`：发布调用方已经打包好的定长行。
- `ApplySgdUpdateFlatRange`：按行范围应用 SGD。

原先的 `BatchGetIndexedFlat` 和 `BulkLoadIndexedFloatRange` 已移除。它们把 `int64 row_id + floats` 布局写进了 `BaseKV`，是 binding 与存储层耦合的主要来源。

## 测试

```bash
# 表核心，参数化 DRAM index，覆盖 lookup / missing / SGD / AdamW / checkpoint
ctest -R test_indexed_embedding_table -VV

# 通用 direct-row 读取契约
ctest -R test_indexed_flat_read -VV

# Python 适配层与配置注入
ctest -R 'recstore_kv_binding_(metadata|functional)' -VV

# 原有 KV engine 契约
ctest -R 'test_kvengine$|test_kvengine_checkpoint' -VV
```

## 兼容说明

`_recstore_kv.LocalKV` 仍保留为原始 key -> value 的兼容入口，但新代码应使用 `LocalIndexedKV`。后者是唯一带 stable row id、missing 分配、稀疏优化器和 checkpoint 语义的受支持路径。
