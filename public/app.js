const $ = (id) => document.getElementById(id);

const MODES = [
  { id: "fast", name: "快速检索", hint: "BM25，不调用模型" },
  { id: "hybrid", name: "混合检索", hint: "BM25 + 语义向量", hybrid: true },
  { id: "compare", name: "并排对比", hint: "BM25 和混合检索", hybrid: true },
  { id: "ask", name: "RAG 问答", hint: "检索后一次性回答" },
  { id: "stream", name: "流式问答", hint: "检索后逐字输出" },
];
const LABEL = { fast: "BM25", hybrid: "混合检索" };
let service = {};
let running;

function el(tag, className = "", ...children) {
  const node = document.createElement(tag);
  node.className = className;
  node.append(...children);
  return node;
}

async function api(method, path, body, signal) {
  const response = await fetch(path, {
    method,
    signal,
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${encodeToken($("token").value)}` },
    body: JSON.stringify(body),
  });
  if (response.ok) return response;
  const { error } = await response.json().catch(() => ({}));
  if (response.status === 401) throw new Error("访问密钥不正确。");
  if (response.status === 503) throw new Error("服务端还没有设置 API_SECRET。");
  if (response.status === 502) throw new Error("模型接口调用失败，请检查服务端的模型地址、名称和密钥。");
  throw new Error(`请求失败（${response.status}）：${error ?? "未知错误"}`);
}

function encodeToken(token) {
  if (/[^\x21-\x7e]/.test(token)) throw new Error("访问密钥只能包含英文字母、数字和符号，且不含空格。");
  return token;
}

/** Mark the parts of a passage that share words (CJK: two or more characters) with the question. */
function highlighted(text, question) {
  const cjk = "\\u3400-\\u9fff\\uf900-\\ufaff\\u3040-\\u30ff";
  const words = new Set();
  for (const [run] of question.matchAll(new RegExp(`[${cjk}]+|(?:(?![${cjk}])[\\p{L}\\p{N}])+`, "gu"))) {
    if (!new RegExp(`^[${cjk}]`, "u").test(run) || run.length === 1) words.add(run);
    else for (let i = 0; i < run.length - 1; i++) words.add(run.slice(i, i + 2));
  }
  const box = el("div", "hit-text");
  if (!words.size) return box.append(text), box;
  const marks = new Uint8Array(text.length);
  const lower = text.toLowerCase();
  if (lower.length === text.length) {
    for (const word of words) {
      const needle = word.toLowerCase();
      for (let at = lower.indexOf(needle); at >= 0; at = lower.indexOf(needle, at + 1)) marks.fill(1, at, at + needle.length);
    }
  }
  for (let i = 0; i < text.length;) {
    let j = i;
    while (j < text.length && marks[j] === marks[i]) j++;
    box.append(marks[i] ? el("mark", "", text.slice(i, j)) : text.slice(i, j));
    i = j;
  }
  return box;
}

function hitList(hits, question, prefix) {
  if (!hits.length) return el("p", "text-body-secondary mb-0 pt-2", "没有匹配的资料。");
  const list = el("div");
  hits.forEach((hit, i) => {
    const item = el("article", "hit",
      el("div", "d-flex justify-content-between gap-3 mb-1",
        el("strong", "hit-source", `[${i + 1}] ${hit.source}`),
        el("span", "small text-body-secondary text-nowrap", `字符 ${hit.start}–${hit.end}`)),
      highlighted(hit.text, question));
    item.id = `${prefix}-${i + 1}`;
    list.append(item);
  });
  return list;
}

const panel = (title, note, ...children) => el("section", "panel p-3 p-md-4 h-100",
  el("div", "d-flex justify-content-between align-items-baseline gap-3 mb-2", el("h2", "h6 fw-bold mb-0", title), note), ...children);
const note = (text) => el("span", "small text-body-secondary text-nowrap", text);
const elapsed = (since) => `${Math.round(performance.now() - since)} ms(含网络)`;

/** Turn [N] into a link when N is a listed source. */
function writeAnswer(box, text, count) {
  box.replaceChildren(...text.split(/(\[\d+\])/).map((part) => {
    const n = Number(/^\[(\d+)\]$/.exec(part)?.[1]);
    if (!(n >= 1 && n <= count)) return part;
    const link = el("a", "cite", part);
    link.href = `#source-${n}`;
    return link;
  }));
}

async function runSearch(mode, request, signal) {
  const since = performance.now();
  const { hits } = await (await api("POST", "/search", { ...request, mode }, signal)).json();
  return panel(`${LABEL[mode]} 结果`, note(elapsed(since)), hitList(hits, request.question, mode));
}

async function* readEvents(response) {
  let buffer = "";
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    const events = (buffer + value).split("\n\n");
    buffer = events.pop();
    for (const event of events) {
      const [, name, data] = /^event: (.*)\ndata: (.*)$/s.exec(event);
      yield [name, JSON.parse(data)];
    }
  }
}

async function runAsk(streaming, request, signal) {
  const since = performance.now();
  const box = el("div", "answer busy");
  const time = note("等待中");
  const sources = el("div", "mt-3");
  const children = [box];
  if (!service.model) children.push(el("p", "small text-body-secondary mt-2 mb-0", "服务端没有配置聊天模型，这里显示的是命中的原文摘录。"));
  $("results").replaceChildren(panel("回答", time, ...children), sources);
  const showSources = (hits) => sources.replaceChildren(panel("出处", note(`${hits.length} 条`), hitList(hits, request.question, "source")));
  try {
    const response = await api("POST", "/ask", { ...request, mode: $("retrieval").value, stream: streaming }, signal);
    if (!streaming) {
      const result = await response.json();
      showSources(result.sources);
      writeAnswer(box, result.answer, result.sources.length);
      time.textContent = elapsed(since);
      return;
    }
    let text = "", count = 0, first = "", finished = false;
    for await (const [name, data] of readEvents(response)) {
      if (name === "sources") showSources(data), count = data.length;
      if (name === "text") {
        first ||= `首字 ${elapsed(since)}`;
        writeAnswer(box, text += data, count);
        time.textContent = first;
      }
      if (name === "error") throw new Error("模型接口调用失败，回答不完整。");
      if (name === "done") finished = true;
    }
    if (!finished) throw new Error("连接中断，回答不完整。");
    time.textContent = `${first} · 总计 ${elapsed(since)}`;
  } finally {
    box.classList.remove("busy");
    if (time.textContent === "等待中") time.textContent = "";
  }
}

function showError(error) {
  $("error").textContent = error instanceof TypeError ? "无法连接服务，请检查网络后重试。" : error.message;
  $("error").hidden = false;
}

const selectedMode = () => document.querySelector("[name=mode]:checked").value;

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  running?.abort();
  const current = running = new AbortController();
  const { signal } = current;
  sessionStorage.setItem("token", $("token").value);
  $("error").hidden = true;
  $("run").textContent = "运行中…";
  $("results").setAttribute("aria-busy", "true");
  const request = { question: $("question").value, limit: Number($("limit").value) };
  const mode = selectedMode();
  try {
    if (mode === "ask" || mode === "stream") await runAsk(mode === "stream", request, signal);
    else if (mode === "compare") {
      const panels = await Promise.all(["fast", "hybrid"].map((m) => runSearch(m, request, signal)));
      if (!signal.aborted) $("results").replaceChildren(el("div", "row g-3", ...panels.map((p) => el("div", "col-md-6", p))));
    } else {
      const result = await runSearch(mode, request, signal);
      if (!signal.aborted) $("results").replaceChildren(result);
    }
  } catch (error) {
    if (!signal.aborted) showError(error);
  } finally {
    if (running === current) {
      $("run").textContent = "运行";
      $("results").removeAttribute("aria-busy");
    }
  }
});

$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  }
});

$("document-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const method = event.submitter?.value ?? "PUT";
  const status = $("document-status");
  const buttons = event.target.querySelectorAll("button");
  buttons.forEach((b) => { b.disabled = true; });
  status.textContent = "处理中…";
  try {
    if (!$("token").value) throw new Error("请先在上方填写访问密钥。");
    const body = { source: $("source").value };
    if (method === "PUT") body.text = $("text").value;
    const result = await (await api(method, "/documents", body)).json();
    sessionStorage.setItem("token", $("token").value);
    if (method === "PUT") status.textContent = result.changed ? "已保存。" : "内容没有变化。";
    else status.textContent = result.removed ? "已删除。" : "没有这个名称的资料。";
  } catch (error) {
    status.textContent = error instanceof TypeError ? "无法连接服务，请重试。" : error.message;
  } finally {
    buttons.forEach((b) => { b.disabled = false; });
  }
});

function render() {
  $("modes").replaceChildren(...MODES.map((mode, i) => {
    const input = el("input");
    Object.assign(input, { type: "radio", name: "mode", id: `mode-${mode.id}`, value: mode.id, checked: i === 0 });
    input.disabled = Boolean(mode.hybrid && !service.hybrid);
    const label = el("label", "", el("strong", "", mode.name), el("small", "", input.disabled ? "需配置向量模型" : mode.hint));
    label.htmlFor = input.id;
    return el("div", "position-relative", input, label);
  }));
  const state = (on, yes, no) => el("li", on ? "on" : "", on ? yes : no);
  $("status").replaceChildren(
    state(service.ok, "服务正常", "服务不可用"),
    state(service.hybrid, "向量模型已配置", "未配置向量模型"),
    state(service.model, "聊天模型已配置", "未配置聊天模型"));
  $("retrieval").options[1].disabled = !service.hybrid;
  $("retrieval").value = service.hybrid ? "hybrid" : "fast";
  $("documents").hidden = !service.writable;
}

$("modes").addEventListener("change", () => {
  $("retrieval-group").hidden = !["ask", "stream"].includes(selectedMode());
});
$("token").value = sessionStorage.getItem("token") ?? "";
try {
  service = await (await fetch("/health")).json();
} catch {
  showError(new TypeError());
}
render();
