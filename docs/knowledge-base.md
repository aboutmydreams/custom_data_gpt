# 快速知识库：初始化、增量更新、检索与问答

这是仓库新增的 **Python API 和本地 CLI**。旧的 Flask `/train`、`/chat`、既有 FAISS / pickle 文件不变；新索引不读取 pickle。索引是数据库，不是模型训练。不会自动下载模型、扫描个人目录或上传数据。

## 1. 五分钟本地跑通：不需要模型、密钥或网络

在仓库根目录运行（Python 3.10+，SQLite 需启用 FTS5；这一路径仅用标准库）：

```sh
mkdir -p .knowledge/docs
printf '%s\n' '工作日退款会在 3 天内到账。' > .knowledge/docs/退款.md
python knowledge_demo.py --db .knowledge/support.sqlite3 init .knowledge/docs
python knowledge_demo.py --db .knowledge/support.sqlite3 ask '退款多久到账？'
```

输出的是**原文摘录**和可核对的位置，不是假装由模型生成的答案：

```text
[1] 工作日退款会在 3 天内到账。
[1] 退款.md (0:16)
```

`start:end` 是按 Python 字符计的左闭右开区间，包含原文中存在的换行；不同文件内容的数值会变化。CLI 每次运行都会重新打开同一库；服务应用应在同一工作线程内复用实例。

## 2. 直接调用 Python 函数

```python
from knowledge_base import KnowledgeBase

with KnowledgeBase(".knowledge/support.sqlite3") as kb:
    print(kb.index_files(".knowledge/docs"))  # {"changed": ..., "unchanged": ...}
    kb.upsert("policy:exchange", "未拆封商品可在七天内换货。")  # 稳定来源 ID，不必是文件
    hits = kb.search("多久可以换货？", mode="fast", limit=3)
    for hit in hits:
        print(hit.source, hit.start, hit.end, hit.text)

    answer = kb.ask("多久可以换货？", max_context_chars=1200)
    print(answer.text)
    for n, hit in enumerate(answer.sources, 1):
        print(f"[{n}]", hit.source, hit.start, hit.end)
    # 显式删除（可选）：kb.remove("policy:exchange")
```

| 函数 | 用途与返回值 |
| --- | --- |
| `KnowledgeBase(database, *, embed=None, embedding_id=None)` | 打开或新建本地库。父目录需已存在。只用词法无需模型；混合检索需同时指定两个嵌入参数以及 NumPy（项目已有依赖）。关闭用 `with` 或 `close()`。 |
| `index_files(root)` | 递归读取指定目录内 UTF-8 的 `.md/.txt` 文件，使用相对路径为 ID；跳过符号链接。逐文件处理，返回变更与未变更个数。对于重命名/删除须显式 `remove(old_id)`。 |
| `upsert(source, text)` / `remove(source)` | 同 ID 替换旧版本；未改动不重新嵌入。均返回是否发生变更。每个来源的更新是原子的，嵌入失败保留旧版；整批导入不是一个事务。 |
| `search(question, *, mode="auto", limit=4, min_similarity=0.30)` | 返回排序后的 `Hit(source,start,end,text)` 列表。fast 只查本地 BM25；hybrid 结合词法与语义；auto 仅在配置嵌入时启用 hybrid。相似度下限只过滤稠密候选，不是答案置信度。 |
| `ask(question, *, generate=None, max_context_chars=2400, **search_options)` | 先检索再生成。`generate(question, evidence) -> str` 只收问题及有编号的证据，不收整个库。返回 `Answer(text,sources)`。未提供回调则返回摘录；无命中不调用模型。 |
| `stream(question, generate_stream, *, max_context_chars=2400, **search_options)` | 回调签名 `(question,evidence) -> Iterable[str]`。迭代时检索一次，先给 sources 事件，再给增量 text 事件。没有证据则不用模型。 |

## 3. 真正的模型问答：混合检索 + 流式输出

用你已经运行并明确授权的 OpenAI 兼容服务（例如本机地址），先确认它支持 `/embeddings` 和 `/chat/completions`；需要两个不同端点时可用两个 provider。模型名必须替换为**实际已部署**的名称；本项目不安装任何模型。下例用新文件，不覆盖上一节的词法库。

```python
import os
from knowledge_base import KnowledgeBase
from knowledge_provider import OpenAIKnowledgeProvider

base = os.environ["KNOWLEDGE_API_BASE"]       # 如 http://127.0.0.1:8000/v1
emb = os.environ["KNOWLEDGE_EMBED_MODEL"]     # 已安装的嵌入模型
provider = OpenAIKnowledgeProvider(
    api_base=base, api_key=os.getenv("KNOWLEDGE_API_KEY"),
    embedding_model=emb, chat_model=os.environ["KNOWLEDGE_CHAT_MODEL"],
)
with KnowledgeBase(".knowledge/support-semantic.sqlite3",
                   embed=provider.embed, embedding_id=base.rstrip("/") + "|" + emb) as kb:
    kb.index_files(".knowledge/docs")       # 初次建库；同文件重复执行不会重算向量
    answer = kb.ask("退款多久到账？", generate=provider.complete, mode="hybrid")
    print(answer.text)
    for n, hit in enumerate(answer.sources, 1):
        print(f"[{n}]", hit.source, hit.start, hit.end)
    for kind, value in kb.stream("退款多久到账？", provider.stream, mode="fast"):
        if kind == "sources":
            print("引用候选：", [h.source for h in value])
        else:
            print(value, end="", flush=True)
```

服务商实现需兼容标准 JSON，流式模式需返回 OpenAI 格式的 `data: ...` SSE 和 `[DONE]`。也可以传入自己的 `embed(list[str]) -> list[list[float]]`、`generate` / `generate_stream`，做本地进程内推理。嵌入 ID 用于防止不同空间混用，同名模型升级时请使用版本化 ID 和新库。没有内置“语义模型”：词法库需从原文重建为带嵌入的新库。

对应 CLI（参数放在子命令之前，`--stream/--fast` 放在问题之后）：

```sh
python knowledge_demo.py --db .knowledge/support-semantic.sqlite3 \
  --api-base "$KNOWLEDGE_API_BASE" --embedding-model "$KNOWLEDGE_EMBED_MODEL" init .knowledge/docs
python knowledge_demo.py --db .knowledge/support-semantic.sqlite3 \
  --api-base "$KNOWLEDGE_API_BASE" --embedding-model "$KNOWLEDGE_EMBED_MODEL" \
  --chat-model "$KNOWLEDGE_CHAT_MODEL" ask '退款多久到账？' --stream
```

**数据边界：**纯词法完全离线。嵌入端在建库/更新时接收新改文档片段，混合检索时接收问题；生成端接收问题及命中摘录。使用远程端点等于向该服务发送这些内容，先确认授权；只允许 HTTPS 或回环 HTTP，不跟随重定向。数据库含原文和向量，按敏感数据保护，勿提交 Git；不要让不受信任的人指定索引目录、API 地址或库文件。一个库不是多租户权限系统，服务封装需自行鉴权、按用户隔离数据库。引用是**传给模型的证据清单**，不是对模型引用真实性的自动背书。

## 4. 为什么快，怎样复测

- 建库时按 1000 字符片段（重叠 120）建立 SQLite FTS5；支持中文/日文连续文本的单字与双字检索。若启用嵌入，则批量生成、归一化并持久化向量。重复导入相同原文时不调用嵌入服务。
- 已知编号、产品名优先 `fast`，完全跳过问题嵌入。概念/同义表达用 `hybrid`：关键词排名和余弦近邻用 reciprocal rank fusion 合并。每个实例只在首次稠密查询或库更新时重载矩阵，查询不重新嵌入原文。
- 生成器只拿前几个片段；默认最多 2400 **字符**（包括证据标签和分隔符，不含系统提示、问题和模型输出，并非 token 数）。流式输出缩短的是看到部分回答的等待，并不消除检索或推理延迟。
- 在本次云端 CPU 上用 `python -m benchmarks.knowledge_search`：1000 篇合成中英混合短文，每篇 1 个片段；重新打开库，5 次暖机，100 次不同精确 SKU 查询全部 top-1 命中。建库 0.319 s，fast 检索 P50 0.109 ms、P95 0.161 ms（Python 3.12.16 / SQLite 3.55.0）。这不是语义质量、真实 LLM 首 token、语音响应或两亿字吞吐量测量。
- 稠密路径是 NumPy 的**精确扫描**，内存随片段数 × 向量维数增长，不是 ANN。大规模部署应先用自己的规模和问题集测冷/热检索、召回与端到端首 token；词法命中也可能不相关。没有重排器、语音链路或跨轮记忆承诺。

回归测试：`python -m unittest discover -s test -p 'test_knowledge*.py' -v`。使用临时库、合成向量和本地回环假服务，不消耗云模型额度。
