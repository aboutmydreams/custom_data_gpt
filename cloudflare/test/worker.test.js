// Runs the Worker against a real local D1 (workerd), with a loopback model endpoint.
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { after, before, test } from "node:test";
import { getPlatformProxy } from "wrangler";
import worker from "../src/index.js";

let proxy, env, model;
const prompts = [];

const call = (method, path, body, { token = "s3cret", vars = {} } = {}) => worker.fetch(
  new Request(`https://kb.test${path}`, {
    method,
    headers: token ? { Authorization: `Bearer ${token}` } : {},
    body: body && JSON.stringify(body),
  }), { ...env, ...vars });
const json = async (...args) => (await call(...args)).json();

before(async () => {
  proxy = await getPlatformProxy({ persist: false });
  env = { DB: proxy.env.DB, API_SECRET: "s3cret" };
  model = createServer(async (req, res) => {
    let raw = "";
    for await (const part of req) raw += part;
    const body = JSON.parse(raw);
    if (req.url.endsWith("/embeddings")) {
      if (body.model === "broken") return res.writeHead(500).end();
      const vector = (t) => (/退款|钱/.test(t) ? [2, 0.1, 0] : /换货/.test(t) ? [0, 3, 0] : [0, 0, 1]);
      return res.end(JSON.stringify({ data: body.input.map((t, index) => ({ index, embedding: vector(t) })).reverse() }));
    }
    prompts.push(body.messages[1].content);
    if (body.model === "broken") return res.writeHead(500).end();
    if (!body.stream) return res.end(JSON.stringify({ choices: [{ message: { content: "三天 [1]" } }] }));
    res.write('data: {"choices":[{"delta":{"content":"三天"}}]}\n\nda');
    res.write('ta: {"choices":[{"delta":{"content":" [1]"}}]}\n\n');
    res.end(body.model === "cut" ? "" : "data: [DONE]\n\n");
  }).listen(0, "127.0.0.1");
  await new Promise((resolve) => model.once("listening", resolve));
});
after(async () => {
  model.close();
  await proxy.dispose();
});

const llm = (name) => ({ vars: { KNOWLEDGE_CHAT_MODEL: name, KNOWLEDGE_API_BASE: `http://127.0.0.1:${model.address().port}/v1` } });

test("authentication fails closed", async () => {
  assert.equal((await call("GET", "/health", null, { token: null })).status, 200);
  assert.equal((await call("POST", "/search", { question: "x" }, { token: null })).status, 401);
  assert.equal((await call("POST", "/search", { question: "x" }, { token: "wrong" })).status, 401);
  assert.equal((await call("PUT", "/documents", { source: "a", text: "b" }, { token: "undefined", vars: { API_SECRET: undefined } })).status, 503);
});

test("documents are added, replaced, deduplicated and removed", async () => {
  assert.deepEqual(await json("PUT", "/documents", { source: "退款", text: "工作日退款会在 3 天内到账。" }), { changed: true });
  assert.deepEqual(await json("PUT", "/documents", { source: "退款", text: "工作日退款会在 3 天内到账。" }), { changed: false });
  assert.deepEqual(await json("POST", "/search", { question: "退款多久到账" }),
    { hits: [{ source: "退款", start: 0, end: 15, text: "工作日退款会在 3 天内到账。" }] });
  await json("PUT", "/documents", { source: "退款", text: "ZX900 新政策" });
  assert.deepEqual(await json("POST", "/search", { question: "工作日" }), { hits: [] });
  assert.equal((await json("POST", "/search", { question: "zx900" })).hits.length, 1);
  assert.deepEqual(await json("DELETE", "/documents", { source: "退款" }), { removed: true });
  assert.deepEqual(await json("DELETE", "/documents", { source: "退款" }), { removed: false });
  assert.deepEqual(await json("POST", "/search", { question: "zx900" }), { hits: [] });
});

test("chunk offsets are code points and the largest document fits D1", async () => {
  const text = "😀甲".repeat(33_000) + "UNIQ42";
  assert.deepEqual(await json("PUT", "/documents", { source: "长文", text }), { changed: true });
  const { hits: [hit] } = await json("POST", "/search", { question: "uniq42" });
  assert.equal(Array.from(text).slice(hit.start, hit.end).join(""), hit.text);
  assert.equal(hit.end, 66_006);
  assert.deepEqual(await json("PUT", "/documents", { source: "长文", text: "语".repeat(100_000) }), { changed: true });
  assert.equal((await call("PUT", "/documents", { source: "长文", text: "语".repeat(100_001) })).status, 413);
  await json("DELETE", "/documents", { source: "长文" });
});

test("ask: excerpts without a model, answers and SSE with one", async () => {
  await json("PUT", "/documents", { source: "退款", text: "退款三天到账" });
  assert.equal((await json("POST", "/ask", { question: "退款" })).answer, "[1] 退款三天到账");
  assert.equal((await json("POST", "/ask", { question: "退款" }, llm("ok"))).answer, "三天 [1]");
  assert.match(prompts.at(-1), /\[1\] 退款三天到账/);
  const text = await (await call("POST", "/ask", { question: "退款", stream: true }, llm("ok"))).text();
  assert.match(text, /^event: sources\n.*退款.*\n\nevent: text\ndata: "三天"\n\nevent: text\ndata: " \[1\]"\n\nevent: done/);
  const calls = prompts.length;
  assert.deepEqual(await json("POST", "/ask", { question: "zzz" }, llm("ok")), { answer: "No matching evidence.", sources: [] });
  assert.equal(prompts.length, calls);
  assert.equal((await call("POST", "/ask", { question: "退款" }, llm("broken"))).status, 502);
  assert.match(await (await call("POST", "/ask", { question: "退款", stream: true }, llm("cut"))).text(), /event: error/);
});

test("hybrid finds synonyms that BM25 misses", async () => {
  const hybrid = llm("ok");
  hybrid.vars.KNOWLEDGE_EMBED_MODEL = "e1";
  for (const [source, text] of [["退款", "退款三天到账"], ["换货", "七天内可换货"]]) {
    assert.deepEqual(await json("PUT", "/documents", { source, text }, hybrid), { changed: true });
    assert.deepEqual(await json("PUT", "/documents", { source, text }, hybrid), { changed: false });
  }
  const sources = async (mode, question = "钱何时回来") =>
    (await json("POST", "/search", { question, mode }, hybrid)).hits.map((h) => h.source);
  assert.deepEqual(await sources("fast"), []);
  assert.deepEqual(await sources("hybrid"), ["退款"]);
  assert.deepEqual(await sources(undefined), ["退款"]);
  assert.equal((await call("POST", "/search", { question: "a", mode: "hybrid" })).status, 400);
  hybrid.vars.KNOWLEDGE_EMBED_MODEL = "broken";
  assert.equal((await call("POST", "/search", { question: "a", mode: "hybrid" }, hybrid)).status, 502);
  assert.equal((await call("PUT", "/documents", { source: "退款", text: "新" }, hybrid)).status, 502);
  assert.deepEqual((await json("POST", "/search", { question: "退款", mode: "fast" })).hits.map((h) => h.source), ["退款"]);
});

test("invalid requests are rejected", async () => {
  for (const body of [{ question: "" }, { question: 1 }, { question: "a", limit: 21 }, { question: "a", stream: "yes" }, { question: "a", mode: "x" }, []]) {
    assert.equal((await call("POST", "/search", body)).status, 400);
  }
  assert.equal((await call("GET", "/search")).status, 405);
  assert.equal((await call("GET", "/nope")).status, 404);
  assert.deepEqual(await json("POST", "/search", { question: '" OR ??' }), { hits: [] });
});
