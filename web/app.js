import { $, api, busy, el, json, money, planFeatures } from "./common.js";

const NAMES = { ask: "问答", documents: "资料", api: "API 接入", plan: "套餐与用量" };
const SAMPLE = {
  name: "示例：售后政策.md",
  text: `# 售后政策

## 退款
工作日提交的退款申请会在 3 天内原路到账，周末提交的顺延至下一个工作日开始计算。

## 换货
未拆封商品签收后 7 天内可以换货，往返运费由我们承担。已拆封商品如有质量问题，请提供照片。

## 保修
设备自购买之日起保修 12 个月。报修请拨打 400-000-0000，工作时间为每天 9:00 到 18:00。人为损坏不在保修范围内。`,
  questions: ["我的钱什么时候回来？", "东西坏了找谁？", "拆开的商品能换吗？"],
};

// The three requests run together, so the workspace appears in one step.
const [config, me, first] = await Promise.all([json("GET", "/api/config"), json("GET", "/api/me"), json("GET", "/api/kbs")]);
let account = me, bases = first.knowledge_bases, documents = [], thread = [], running, view;

const base = () => $("base").value;
const path = (rest = "", id = base()) => `/api/kbs/${id}${rest}`;
const scroll = () => { $("thread").scrollTop = $("thread").scrollHeight; };
const button = (text, className, onClick) => {
  const node = el("button", `btn ${className}`, text);
  node.type = "button";
  node.addEventListener("click", () => busy(node, onClick));
  return node;
};

let toastTimer;
function toast(text, keep = false) {
  clearTimeout(toastTimer);
  $("toast").textContent = text;
  $("toast").hidden = false;
  if (!keep) toastTimer = setTimeout(() => { $("toast").hidden = true; }, 3500);
}

/** One dialog for every question. Resolves to the field values, or null when cancelled. */
function ask({ title, text, fields = [], confirm, danger, wide }) {
  const inputs = fields.map(({ label, value = "", max, rows, match }) => {
    const input = el(rows ? "textarea" : "input", "form-control mb-3");
    Object.assign(input, { value, maxLength: max ?? 200, required: true, ...(rows && { rows }) });
    if (match) input.addEventListener("input", () => input.setCustomValidity(input.value === match ? "" : `请输入 ${match}`));
    if (match) input.setCustomValidity(`请输入 ${match}`);
    return { input, node: el("label", "form-label d-block", label, input) };
  });
  const cancel = el("button", "btn btn-outline-secondary", "取消");
  cancel.type = "button";
  const submit = el("button", `btn ${danger ? "btn-danger" : "btn-primary"}`, confirm);
  $("dialog").classList.toggle("wide", Boolean(wide));
  $("dialog-form").replaceChildren(el("h2", "h5 fw-bold", title), ...(text ? [el("p", "", text)] : []),
    ...inputs.map((i) => i.node), el("div", "d-flex justify-content-end gap-2 mt-2", cancel, submit));
  return new Promise((resolve) => {
    let result = null;
    cancel.onclick = () => $("dialog").close();
    $("dialog-form").onsubmit = () => { result = inputs.map((i) => i.input.value); };
    $("dialog").onclose = () => resolve(result);
    $("dialog").showModal();
  });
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

function hits(list, question) {
  if (!list.length) return el("p", "text-body-secondary mb-0", "没有匹配的资料。");
  return el("div", "", ...list.map((hit, i) => el("article", "hit",
    el("div", "d-flex justify-content-between gap-3 mb-1", el("strong", "hit-source", `[${i + 1}] ${hit.source}`),
      el("span", "small text-body-secondary text-nowrap", `第 ${hit.start}–${hit.end} 字符`)),
    highlighted(hit.text, question))));
}
const phrasesNote = (phrases) => (phrases?.length ? [el("p", "small text-body-secondary mb-2", `同时查找了：${phrases.join("、")}`)] : []);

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

// --- ask

/** A question with its answer area. Citations open the matching source below the answer. */
function turn(question) {
  const answer = el("div", "answer");
  const list = el("div");
  const summary = el("summary", "", "出处");
  const sources = el("details", "sources", summary, list);
  sources.hidden = true;
  const node = el("article", "turn", el("p", "bubble", question), answer, sources);
  let count = 0;
  return {
    node, answer,
    sources(items, phrases) {
      count = items.length;
      summary.textContent = `${count} 条出处`;
      sources.hidden = !count;
      list.replaceChildren(...phrasesNote(phrases), hits(items, [question, ...(phrases ?? [])].join(" ")));
    },
    write(text) {
      answer.replaceChildren(...text.replaceAll("**", "").replace(/^(\s*)[*-] +/gm, "$1• ").split(/(\[\d+\])/).map((part) => {
        const n = Number(/^\[(\d+)\]$/.exec(part)?.[1]);
        if (!(n >= 1 && n <= count)) return part;
        const link = el("button", "cite", part);
        link.type = "button";
        link.addEventListener("click", () => {
          sources.open = true;
          const target = list.querySelectorAll(".hit")[n - 1];
          list.querySelectorAll(".hit.on").forEach((hit) => hit.classList.remove("on"));
          target.classList.add("on");
          target.scrollIntoView({ block: "nearest", behavior: "smooth" });
        });
        return link;
      }));
    },
  };
}

function emptyThread() {
  const ready = documents.length > 0;
  const sample = documents.length === 1 && documents[0].name === SAMPLE.name;
  const actions = ready
    ? (sample ? SAMPLE.questions : []).map((question) => button(question, "btn-outline-secondary", () => submit(question)))
    : [button("上传文件", "btn-primary", () => $("files").click()), button("用示例资料试试", "btn-outline-secondary", addSample)];
  return el("div", "empty", el("h1", "h3 fw-bold", ready ? "想知道什么？" : "先添加一份资料"),
    el("p", "text-body-secondary", ready ? `会从“${$("base").selectedOptions[0].text}”的 ${documents.length} 份资料里找答案，并标明出处。`
      : "把 .txt 或 .md 文件拖到这里，几秒后就能提问。"),
    el("div", "d-flex flex-wrap justify-content-center gap-2", ...actions));
}

function renderThread() {
  $("clear").hidden = !thread.length;
  if (!thread.length) return $("thread").replaceChildren(emptyThread());
  $("thread").replaceChildren(...thread.map((message) => {
    const item = turn(message.question);
    item.sources(message.sources);
    item.write(message.answer);
    return item.node;
  }));
  scroll();
}

async function answerQuestion(item, question, mode, signal) {
  item.answer.classList.add("busy");
  item.answer.textContent = "正在查找资料";
  try {
    const previous = thread.at(-1)?.question;
    const response = await api("POST", path("/ask"), { question, mode, previous, stream: true }, signal);
    let text = "", found = [], finished = false;
    for await (const [name, data] of readEvents(response)) {
      if (name === "sources") {
        item.sources(data.sources, data.phrases);
        found = data.sources;
        item.answer.textContent = "";
      }
      if (name === "text") item.write(text += data);
      if (name === "error") throw new Error(data);
      if (name === "done") finished = true;
      scroll();
    }
    if (!finished) throw new Error("连接中断，回答不完整。");
    thread.push({ question, answer: text, sources: found });
    $("clear").hidden = false;
  } catch (error) {
    if (item.answer.textContent === "正在查找资料") item.answer.textContent = "没有完成。";
    throw error;
  } finally {
    item.answer.classList.remove("busy");
  }
}

async function searchOnly(item, question, modes, signal) {
  item.answer.textContent = "正在查找资料";
  const columns = await Promise.all(modes.map(async (mode) => {
    const since = performance.now();
    const result = await json("POST", path("/search"), { question, mode }, signal);
    return el("div", "col-md", el("div", "panel p-3 h-100", el("div", "d-flex justify-content-between mb-2",
      el("strong", "", mode === "fast" ? "BM25" : "智能检索"),
      el("span", "small text-body-secondary", `${Math.round(performance.now() - since)} ms（含网络）`)),
      ...phrasesNote(result.phrases), hits(result.hits, [question, ...result.phrases].join(" "))));
  }));
  item.answer.replaceChildren(el("div", "row g-3", ...columns));
}

function submit(question) {
  if (running) return;
  const mode = $("mode").value;
  $("error").hidden = true;
  if ($("thread").querySelector(".empty")) $("thread").replaceChildren();
  const item = turn(question);
  $("thread").append(item.node);
  scroll();
  $("question").value = "";
  resize();
  const current = running = new AbortController();
  // Not awaited by the caller: suggestion buttons vanish as soon as the thread starts.
  busy($("run"), async () => {
    try {
      if (mode === "search" || mode === "compare") await searchOnly(item, question, mode === "search" ? ["fast"] : ["fast", "hybrid"], current.signal);
      else await answerQuestion(item, question, mode, current.signal);
    } catch (error) {
      if (current.signal.aborted) return;
      if (item.answer.textContent === "正在查找资料") item.answer.textContent = "没有完成。";
      $("question").value ||= question;
      throw error;
    } finally {
      if (running === current) running = null;
      refreshAccount();
      scroll();
    }
  });
}

function resize() {
  $("question").style.height = "auto";
  $("question").style.height = `${Math.min($("question").scrollHeight, 180)}px`;
}
$("question").addEventListener("input", resize);
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("ask-form").requestSubmit();
  }
});
$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if ($("question").value.trim()) submit($("question").value.trim());
});
$("clear").addEventListener("click", () => busy($("clear"), async () => {
  if (!await ask({ title: "清空问答记录？", text: "只删除这个知识库的问答记录，资料不受影响。", confirm: "清空", danger: true })) return;
  await api("DELETE", path("/messages"));
  thread = [];
  renderThread();
}));

// --- documents

async function refreshDocuments() {
  const id = base();
  const result = await json("GET", path("/documents"));
  if (id !== base()) return;
  documents = result.documents;
  $("doc-count").textContent = documents.length || "";
  const current = bases.find((b) => b.id === id);
  if (current && current.documents !== documents.length) {
    current.documents = documents.length;
    renderBases();
  }
  $("documents").replaceChildren(documents.length
    ? el("div", "panel rows", ...documents.map((doc) => {
      const open = el("button", "row-title", el("strong", "", doc.name),
        el("span", "small text-body-secondary", `${doc.chars.toLocaleString()} 字符 · ${new Date(doc.updated_at).toLocaleDateString()}`));
      open.type = "button";
      open.addEventListener("click", () => busy(open, () => edit(doc.id)));
      return el("div", "", open, button("删除", "btn-sm btn-link text-danger", async () => {
        if (!await ask({ title: `删除“${doc.name}”？`, text: "删除后，回答不会再用到这份资料。", confirm: "删除", danger: true })) return;
        await api("DELETE", path(`/documents/${doc.id}`));
        await changed("已删除。");
      }));
    }))
    : el("div", "panel empty", el("p", "text-body-secondary", "还没有资料。把文件拖到这里，或者上传、粘贴文本。"),
      button("用示例资料试试", "btn-outline-secondary", addSample)));
}

/** After any change: refresh the list, the empty state and the usage meter. */
async function changed(message) {
  await Promise.all([refreshDocuments(), refreshAccount()]);
  if (!thread.length) renderThread();
  toast(message);
}

async function edit(id) {
  const doc = id ? await json("GET", path(`/documents/${id}`)) : { name: "", content: "" };
  const values = await ask({ title: id ? "编辑资料" : "粘贴文本", confirm: "保存", wide: true, fields: [
    { label: "名称", value: doc.name }, { label: "正文", value: doc.content, rows: 14, max: 200000 }] });
  if (!values) return;
  const [name, text] = values;
  toast("正在保存…", true);
  try {
    await api("PUT", path("/documents"), { name, text });
    if (id && name.trim() !== doc.name) await api("DELETE", path(`/documents/${id}`));
  } catch (error) {
    $("toast").hidden = true;
    throw error;
  }
  await changed("已保存。");
}

async function addSample() {
  await api("PUT", path("/documents"), { name: SAMPLE.name, text: SAMPLE.text });
  await changed("示例资料已添加，选一个问题试试。");
  open("ask");
}

async function upload(files) {
  const failures = [], target = base();
  for (const [i, file] of files.entries()) {
    toast(`正在添加 ${i + 1} / ${files.length}：${file.name}`, true);
    try {
      if (!/\.(txt|md)$/i.test(file.name)) throw new Error("只支持 .txt 和 .md");
      let text;
      try {
        text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
      } catch {
        throw new Error("不是 UTF-8 文本");
      }
      await api("PUT", path("/documents", target), { name: file.name, text });
    } catch (error) {
      failures.push(`${file.name}：${error.message}`);
    }
  }
  $("toast").hidden = true;
  const added = files.length - failures.length;
  if (added) await changed(`已添加 ${added} 份资料，可以提问了。`);
  if (failures.length) $("toast").hidden = true;
  if (failures.length) throw new Error(`已添加 ${added} 份，有 ${failures.length} 份没有添加。${failures.join("；")}`);
}
$("files").addEventListener("change", () => {
  const files = [...$("files").files];
  $("files").value = "";
  if (files.length) busy($("files"), () => upload(files));
});
$("write").addEventListener("click", () => busy($("write"), () => edit()));

let depth = 0;
const dragging = (event) => event.dataTransfer?.types.includes("Files") && !$("dialog").open;
addEventListener("dragenter", (event) => { if (dragging(event)) depth++, $("drop").hidden = false; });
addEventListener("dragleave", (event) => { if (dragging(event) && --depth <= 0) depth = 0, $("drop").hidden = true; });
addEventListener("dragover", (event) => event.preventDefault());
addEventListener("drop", (event) => {
  event.preventDefault();
  depth = 0;
  $("drop").hidden = true;
  const files = [...event.dataTransfer.files];
  if (files.length && !$("dialog").open) busy($("files"), () => upload(files));
});

// --- knowledge bases

function renderBases(selected = base()) {
  $("base-count").textContent = `知识库 ${bases.length} / ${account.limits.knowledge_bases}`;
  $("base").replaceChildren(...bases.map((b) => new Option(b.name, b.id, false, b.id === selected)));
  $("base-list").replaceChildren(...bases.map((b) => {
    const item = el("button", "", el("span", "", b.name), el("small", "", String(b.documents)));
    item.type = "button";
    item.title = `${b.name}，${b.documents} 份资料`;
    if (b.id === base()) item.setAttribute("aria-current", "true");
    item.addEventListener("click", () => switchBase(b.id));
    return el("li", "", item);
  }));
}
/** From the sidebar: show that base, staying on documents if that is what is open. */
function switchBase(id) {
  open(view === "documents" ? "documents" : "ask");
  if (id === base()) return;
  $("base").value = id;
  busy($("base"), openBase);
}
async function openBase() {
  running?.abort();
  running = null;
  localStorage.setItem("base", base());
  renderBases();
  const id = base();
  documents = [];
  thread = [];
  $("thread").replaceChildren();
  const [history] = await Promise.all([json("GET", path("/messages")), refreshDocuments()]);
  if (id !== base()) return;
  thread = history.messages;
  renderThread();
  renderExamples();
}
$("base").addEventListener("change", () => busy($("base"), openBase));
$("rename-base").addEventListener("click", () => busy($("rename-base"), async () => {
  const current = bases.find((b) => b.id === base());
  const values = await ask({ title: "重命名知识库", confirm: "保存", fields: [{ label: "名称", value: current.name, max: 80 }] });
  if (!values) return;
  current.name = (await json("PATCH", path("", current.id), { name: values[0] })).name;
  renderBases();
  if (!thread.length) renderThread();
  renderExamples();
}));
$("new-base").addEventListener("click", () => busy($("new-base"), async () => {
  const { name, knowledge_bases: max } = account.limits;
  if (bases.length >= max) throw new Error(`${name}最多 ${max} 个知识库，可以删除一个，或在“套餐与用量”里升级。`);
  const values = await ask({ title: "新建知识库", confirm: "新建", fields: [{ label: "名称", max: 80 }] });
  if (!values) return;
  const created = await json("POST", "/api/kbs", { name: values[0] });
  bases.push(created);
  renderBases(created.id);
  $("base").value = created.id;
  await Promise.all([openBase(), refreshAccount()]);
  open("ask");
}));
$("delete-base").addEventListener("click", () => busy($("delete-base"), async () => {
  const { name } = bases.find((b) => b.id === base());
  if (!await ask({ title: `删除知识库“${name}”？`, text: "里面的资料和问答记录会一起删除，无法恢复。", confirm: "删除", danger: true })) return;
  await api("DELETE", path());
  bases = (await json("GET", "/api/kbs")).knowledge_bases;
  renderBases(bases[0].id);
  await Promise.all([openBase(), refreshAccount()]);
}));

// --- API

function renderExamples() {
  $("example-base").textContent = `下面的示例使用当前知识库“${$("base").selectedOptions[0].text}”。`;
  const headers = `  -H "Authorization: Bearer $KB_API_KEY" \\
  -H "Content-Type: application/json" \\`;
  $("example-ask").textContent = `curl ${location.origin}${path("/ask")} \\
${headers}
  -d '{"question": "退款多久到账？", "stream": false}'`;
  $("example-put").textContent = `curl -X PUT ${location.origin}${path("/documents")} \\
${headers}
  -d '{"name": "售后政策.md", "text": "工作日退款会在 3 天内到账。"}'`;
}
async function refreshKeys() {
  const { keys } = await json("GET", "/api/keys");
  $("keys").replaceChildren(keys.length ? el("div", "panel rows", ...keys.map((key) => el("div", "",
    el("div", "", el("strong", "d-block", key.name), el("span", "small text-body-secondary",
      `${key.hint} · ${key.last_used_at ? `上次使用 ${new Date(key.last_used_at).toLocaleString()}` : "还没有使用过"}`)),
    button("删除", "btn-sm btn-link text-danger", async () => {
      if (!await ask({ title: `删除密钥“${key.name}”？`, text: "使用它的程序会立即无法访问。", confirm: "删除", danger: true })) return;
      await api("DELETE", `/api/keys/${key.id}`);
      await refreshKeys();
    })))) : el("p", "text-body-secondary", "还没有密钥。"));
}
$("new-key").addEventListener("click", () => busy($("new-key"), async () => {
  const values = await ask({ title: "创建 API 密钥", confirm: "创建", fields: [{ label: "用在哪里，例如：官网客服", max: 60 }] });
  if (!values) return;
  const { key } = await json("POST", "/api/keys", { name: values[0] });
  await refreshKeys();
  if (await ask({ title: "保存你的密钥", text: "关闭后不会再显示。", confirm: "复制并关闭", fields: [{ label: "API 密钥", value: key }] })) {
    await navigator.clipboard.writeText(key);
    toast("密钥已复制。");
  }
}));

// --- plan and account

function meter(label, used, limit) {
  const bar = el("progress");
  Object.assign(bar, { max: limit, value: used });
  bar.setAttribute("aria-label", label);
  return el("div", "", el("div", "d-flex justify-content-between small mb-1", el("span", "", label),
    el("span", "", `${used.toLocaleString()} / ${limit.toLocaleString()}`)), bar);
}
function renderAccount() {
  const { usage, limits, plan } = account;
  $("who").textContent = account.email;
  $("who").title = account.email;
  $("usage").hidden = false;
  $("usage").replaceChildren(meter("本月问答", usage.questions, limits.questions),
    el("span", "small", plan === "free" && config.billing ? "升级到专业版" : limits.name));
  $("plan-summary").textContent = `当前是${limits.name}${account.pro_until ? `，有效期至 ${new Date(account.pro_until).toLocaleDateString()}` : ""}。${account.d1v ? "已关联 d1v 账号。" : ""}`;
  $("meters").replaceChildren(el("div", "d-grid gap-3", meter("本月问答", usage.questions, limits.questions),
    meter("知识库", usage.knowledge_bases, limits.knowledge_bases), meter("资料字符", usage.chars, limits.chars)));
  const billing = config.billing;
  $("upgrade").replaceChildren(...Object.entries(config.plans).map(([id, item]) => {
    const current = id === plan;
    const price = id === "free" ? "免费" : billing ? money(billing) : "即将开放";
    const card = el("div", `panel p-4 h-100 d-flex flex-column${id === "pro" ? " pro" : ""}`,
      el("div", "d-flex justify-content-between align-items-center", el("h2", "h5 fw-bold mb-0", item.name),
        ...(current ? [el("span", "badge-now", "当前套餐")] : [])),
      el("p", "my-3", el("span", "price", price), id === "pro" && billing ? ` / ${billing.days} 天，不自动续费` : ""),
      el("ul", "mb-4", ...planFeatures(item).map((text) => el("li", "", text))));
    if (id === "pro" && billing) {
      card.append(button(current ? `续 ${billing.days} 天` : "升级到专业版", "btn-primary mt-auto", async () => {
        location.assign((await json("POST", "/api/billing/checkout")).url);
      }));
      if (!billing.live) card.append(el("p", "small text-body-secondary mt-2 mb-0", "当前是测试支付，不会真正扣款。"));
    }
    return el("div", "col-md-6", card);
  }));
}
async function refreshAccount() {
  try {
    account = await json("GET", "/api/me");
    renderAccount();
    renderBases();
  } catch { /* the meter is only a hint; the next refresh corrects it */ }
}
$("usage").addEventListener("click", () => open("plan"));
$("logout").addEventListener("click", () => busy($("logout"), async () => {
  await api("POST", "/api/auth/logout");
  localStorage.removeItem("base");
  location.assign("/");
}));
$("delete-account").addEventListener("click", () => busy($("delete-account"), async () => {
  if (!await ask({ title: "永久删除账户？", text: "全部资料、问答记录和 API 密钥都会删除，剩余的专业版时间也会失效，无法恢复。",
    confirm: "永久删除", danger: true, fields: [{ label: `输入 ${account.email} 确认`, max: 254, match: account.email }] })) return;
  await api("DELETE", "/api/me");
  localStorage.removeItem("base");
  location.assign("/");
}));

/** Back from checkout: the payment can take a few seconds to be recorded. */
async function confirmPayment() {
  history.replaceState(null, "", "/app#plan");
  const before = me.pro_until;
  for (let i = 0; i < 20; i++) {
    if (account.pro_until && (account.pro_until !== before || i === 0)) return toast("支付成功，专业版已开通。");
    toast("正在确认支付…", true);
    await new Promise((resolve) => setTimeout(resolve, 3000));
    await refreshAccount();
  }
  toast("还没有收到支付结果。到账后会自动开通，稍后刷新即可。");
}

// --- navigation

function menu(on) {
  document.body.classList.toggle("menu-open", on);
}
function open(name) {
  view = name in NAMES ? name : "ask";
  if (location.hash !== `#${view}`) history.pushState(null, "", `#${view}`);
  for (const node of document.querySelectorAll("[data-view]")) {
    if (node.dataset.view === view) node.setAttribute("aria-current", "page");
    else node.removeAttribute("aria-current");
  }
  for (const id of Object.keys(NAMES)) $(`view-${id}`).hidden = id !== view;
  const inBase = view === "ask" || view === "documents";
  $("base-tools").hidden = $("tabs").hidden = !inBase;
  document.querySelector(".topbar").classList.toggle("plain", !inBase);
  $("page-title").hidden = inBase;
  $("page-title").textContent = NAMES[view];
  for (const item of $("base-list").querySelectorAll("button")) item.classList.toggle("dim", !inBase);
  $("error").hidden = true;
  menu(false);
  if (view === "ask") scroll();
  if (view === "api") busy($("new-key"), refreshKeys);
}
addEventListener("click", (event) => {
  const target = event.target.closest("[data-view]");
  if (target) open(target.dataset.view);
});
addEventListener("popstate", () => open(location.hash.slice(1)));
$("menu").addEventListener("click", () => menu(true));
$("scrim").addEventListener("click", () => menu(false));

if (!config.hybrid) for (const value of ["hybrid", "compare"]) $("mode").querySelector(`[value=${value}]`).disabled = true;
$("mode").value = config.hybrid ? "hybrid" : "fast";
const paid = new URLSearchParams(location.search).has("paid");
renderBases(bases.find((b) => b.id === localStorage.getItem("base"))?.id ?? bases[0].id);
renderAccount();
open(location.hash.slice(1));
document.body.classList.add("ready");
await busy($("base"), openBase);
if (paid) confirmPayment();
