# 部署到 Vercel 或 Cloudflare

两个平台用同一套 HTTP 接口和同一个网页（`public/`）。旧的 Flask 服务（`main_api.py`）不变，也不会被部署：FAISS、LangChain 和本地文件写入不适合无服务器环境。

| | Vercel | Cloudflare |
| --- | --- | --- |
| 代码 | `api/index.py`，直接复用 `knowledge_base.py` | `cloudflare/`,JavaScript 移植版 |
| 资料存放 | 仓库里的 `knowledge_docs/`，冷启动时建索引 | D1 数据库，持久保存 |
| 更新资料 | 改文件后重新部署 | 网页或 `PUT /documents`，立即生效 |
| 适合 | 少量、不常变的资料 | 需要在线增删的资料 |

## Vercel

1. 把 `.md` / `.txt`（UTF-8）放进 `knowledge_docs/`，删掉 `示例.md`。
2. 在 Vercel 导入这个仓库，Root Directory 保持仓库根目录，其余不用改。
3. 在 Settings → Environment Variables 设置下面的变量，然后重新部署。

配置向量模型后，每个新实例第一次混合检索都要为全部资料重新计算向量，会变慢并产生费用。资料较多时请用 Cloudflare 版。

## Cloudflare

需要 Node.js 22 或更高版本。首次部署会自动创建 D1 数据库，表在第一次请求时创建。

```sh
cd cloudflare
npm install
npx wrangler login
npx wrangler deploy
npx wrangler secret put API_SECRET
npx wrangler secret put KNOWLEDGE_API_KEY   # 用模型时才需要
```

模型名和地址不是机密，写在 `wrangler.jsonc` 的 `vars` 里再部署。本地试用：在 `cloudflare/.dev.vars` 写 `API_SECRET=dev-secret`，然后 `npm run dev`。

- 单篇资料最多 10 万字符，更长的请拆分。
- 更换向量模型后，需要把资料重新 `PUT` 一次。
- 混合检索会逐条比较全部向量，耗时随资料量增长。免费版 Worker 的 CPU 时间很短，混合检索或导入长文可能超限。

## 环境变量

| 变量 | 必填 | 说明 |
| --- | --- | --- |
| `API_SECRET` | 是 | 访问密钥，用足够长的随机英文数字。没有设置时接口返回 503 |
| `KNOWLEDGE_CHAT_MODEL` | 否 | 聊天模型名。不设置时问答返回原文摘录 |
| `KNOWLEDGE_EMBED_MODEL` | 否 | 向量模型名。不设置时只有 BM25 |
| `KNOWLEDGE_API_KEY` | 用模型时 | 模型服务的密钥 |
| `KNOWLEDGE_API_BASE` | 否 | OpenAI 兼容地址，默认 `https://api.openai.com/v1` |

聊天和向量使用同一个地址和密钥。启用模型后，问题和命中的摘录会发给模型服务;启用向量后，资料全文也会发过去。

## 接口

除 `/health` 外都需要 `Authorization: Bearer <API_SECRET>`。所有人共用一个密钥，没有按用户隔离。

| 接口 | 请求 | 返回 |
| --- | --- | --- |
| `GET /health` | | `{ok, hybrid, model, writable}` |
| `POST /search` | `{question, limit?, mode?}` | `{hits: [{source, start, end, text}]}` |
| `POST /ask` | `{question, limit?, mode?, stream?}` | `{answer, sources}`，或 SSE |
| `PUT /documents` | `{source, text}` | `{changed}`，仅 Cloudflare |
| `DELETE /documents` | `{source}` | `{removed}`，仅 Cloudflare |

`mode` 是 `fast` 或 `hybrid`，默认在配置了向量模型时用 `hybrid`。`limit` 为 1 到 20，默认 4。`stream: true` 依次返回 `sources`、多个 `text`，最后是 `done` 或 `error` 事件。

```sh
curl https://你的域名/ask \
  -H "Authorization: Bearer $API_SECRET" -H 'Content-Type: application/json' \
  -d '{"question":"退款多久到账？","stream":true}'
```
