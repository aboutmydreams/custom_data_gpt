# 在线版（多用户）

用户用 d1v 账号或邮箱验证码登录，上传资料，然后提问或通过 API 接入。代码在 `saas/`（后端）和 `web/`（页面），运行在 Vercel 和 Postgres 上。

不再使用 `API_SECRET`：网页用登录后的会话，外部系统用用户自己创建的 API 密钥，两者都只能访问该用户的数据。

## 本地运行

需要 Python 3.10+，以及带 pgvector 的 Postgres。

```sh
pip install -r requirements.txt
cp .env.example .env        # 或用 d1v init 生成，再补上“Set by you”部分
python -m saas.dev 3000     # http://localhost:3000
```

表会在第一次请求时自动创建。d1v 登录只在 `D1V_OAUTH_APP_ORIGINS` 列出的域名上可用，本地请用邮箱登录。

测试会清空数据库，请用单独的库：

```sh
TEST_DATABASE_URL=postgresql://localhost/kb_test python -m unittest discover -s test -p 'test_knowledge*.py'
```

## 环境变量

d1v 会写入数据库、Resend、登录、支付和模型网关的变量，见 `.env.example`。需要自己设置的：

| 变量 | 说明 |
| --- | --- |
| `KNOWLEDGE_CHAT_MODEL` | 回答用的模型。不设置时返回原文摘录 |
| `KNOWLEDGE_REWRITE_MODEL` | 智能检索用的小模型，提问时补充同义说法 |
| `KNOWLEDGE_EMBED_MODEL` | 可选。设置后智能检索改用向量；d1v 网关目前没有向量模型 |
| `KNOWLEDGE_API_BASE`、`KNOWLEDGE_API_KEY` | 可选。改用其他 OpenAI 兼容服务 |
| `BILLING_PRODUCT_ID` | d1v Pay 的一次性商品。不设置时不显示付费 |
| `BILLING_MODE` | `live` 才会真实扣款，其他值都是测试支付 |

更换向量模型后，已有资料需要重新保存一次。

## 套餐和付费

额度和价格在 `saas/plans.py`。改价格时，d1v Pay 商品的价格要一起改，两边不一致时不能下单。

- 专业版是一次性购买 30 天，不自动续费；提前续费会累加时间。
- 是否已付款以 d1v Pay 的交易记录为准，用户打开控制台时核对。只核对最近 3 天的订单。
- 退款后不会自动收回专业版，需要手动修改 `users.pro_until`。
- 每次调用了模型的提问或检索计 1 次，失败不计。只用 BM25 的检索不计。
- 到期后资料保留，仍可查看和做 BM25 检索。

## API

请求带上 `Authorization: Bearer <API 密钥>`。`{id}` 是知识库 ID，从 `GET /api/kbs` 获取。

| 接口 | 请求 | 返回 |
| --- | --- | --- |
| `GET /api/kbs` | | `{knowledge_bases: [{id, name, documents, chars}]}` |
| `POST /api/kbs` | `{name}` | 新的知识库 |
| `PATCH /api/kbs/{id}` | `{name}` | `{name}` |
| `DELETE /api/kbs/{id}` | | `{ok}` |
| `GET /api/kbs/{id}/documents` | | `{documents: [{id, name, chars, updated_at}]}` |
| `PUT /api/kbs/{id}/documents` | `{name, text}` | `{changed}`，同名会替换 |
| `GET`、`DELETE /api/kbs/{id}/documents/{文档 id}` | | 正文，或 `{ok}` |
| `POST /api/kbs/{id}/search` | `{question, mode?, limit?, previous?}` | `{hits, phrases}` |
| `POST /api/kbs/{id}/ask` | 同上，加 `stream?` | `{answer, sources, phrases}`，或 SSE |

- `mode`：`fast` 只用 BM25；`hybrid` 是智能检索，默认值。
- `previous`：上一个问题，用来理解“那周末呢？”这样的追问。
- `stream: true` 依次返回 `sources`、多个 `text`，最后是 `done` 或 `error` 事件。
- 错误返回 `{error}`：401 密钥无效，402 额度用完，404 没有找到，429 太频繁，502 模型调用失败。

## 数据

Postgres 保存邮箱、资料原文、问答记录和哈希后的会话、验证码、API 密钥。提问时，问题和命中的摘录会发给模型服务。用户可以在“套餐与用量”里删除账户，全部内容会一起删除，只保留不含用户信息的订单记录。
