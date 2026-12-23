import { ensureSchema, evidenceFor, remove, search, sha256, upsert } from "./knowledge.js";
import { complete, embed, stream } from "./provider.js";

const MAX_BODY = 1024 * 1024;
const MAX_TEXT = 100_000; // keeps the token payload below D1's 2 MB bound-value limit
const NO_MATCH = "No matching evidence.";

class HTTPError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

const embedderFor = (env) => env.KNOWLEDGE_EMBED_MODEL
  ? { model: env.KNOWLEDGE_EMBED_MODEL, embed: (texts) => embed(env, texts) } : null;

async function viaModel(work) {
  try {
    return await work();
  } catch (error) {
    console.error(error);
    throw new HTTPError(502, "model request failed");
  }
}

async function authorize(request, env) {
  if (!env.API_SECRET) throw new HTTPError(503, "API_SECRET is not configured");
  const given = await sha256(request.headers.get("Authorization") ?? "");
  // Comparing digests leaks nothing useful about the secret through timing.
  if (given !== await sha256(`Bearer ${env.API_SECRET}`)) throw new HTTPError(401, "invalid or missing bearer token");
}

async function readBody(request) {
  if (Number(request.headers.get("Content-Length")) > MAX_BODY) throw new HTTPError(413, "request body too large");
  const raw = await request.arrayBuffer();
  if (raw.byteLength > MAX_BODY) throw new HTTPError(413, "request body too large");
  let body;
  try {
    body = JSON.parse(new TextDecoder().decode(raw));
  } catch {
    throw new HTTPError(400, "body must be JSON");
  }
  if (body === null || typeof body !== "object" || Array.isArray(body)) {
    throw new HTTPError(400, "body must be a JSON object");
  }
  return body;
}

function readQuestion(body, hybridAvailable) {
  const { question, limit = 4, stream: streaming = false, mode = hybridAvailable ? "hybrid" : "fast" } = body;
  if (typeof question !== "string" || !question.trim() || Array.from(question).length > 8000) {
    throw new HTTPError(400, "question must be 1..8000 characters");
  }
  if (!Number.isInteger(limit) || limit < 1 || limit > 20) {
    throw new HTTPError(400, "limit must be an integer from 1 to 20");
  }
  if (typeof streaming !== "boolean") throw new HTTPError(400, "stream must be a boolean");
  if (mode !== "fast" && mode !== "hybrid") throw new HTTPError(400, "mode must be fast or hybrid");
  if (mode === "hybrid" && !hybridAvailable) throw new HTTPError(400, "hybrid search requires KNOWLEDGE_EMBED_MODEL");
  return { question, limit, mode, streaming };
}

function eventStream(env, question, sources, evidence) {
  async function* events() {
    const event = (name, data) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`;
    yield event("sources", sources);
    try {
      if (!sources.length) yield event("text", NO_MATCH);
      else if (!env.KNOWLEDGE_CHAT_MODEL) yield event("text", evidence);
      else for await (const delta of stream(env, question, evidence)) yield event("text", delta);
      yield event("done", {});
    } catch (error) {
      console.error(error);
      yield event("error", "model request failed");
    }
  }
  const iterator = events();
  const encoder = new TextEncoder();
  const body = new ReadableStream({
    async pull(controller) {
      const { done, value } = await iterator.next();
      if (done) controller.close();
      else controller.enqueue(encoder.encode(value));
    },
    cancel: () => iterator.return(),
  });
  return new Response(body, {
    headers: { "Content-Type": "text/event-stream; charset=utf-8", "Cache-Control": "no-cache" },
  });
}

async function documents(request, env) {
  if (request.method !== "PUT" && request.method !== "DELETE") throw new HTTPError(405, "use PUT or DELETE");
  const { source, text } = await readBody(request);
  if (typeof source !== "string" || !source.trim() || source.length > 500) {
    throw new HTTPError(400, "source must be 1..500 characters");
  }
  if (request.method === "DELETE") {
    await ensureSchema(env.DB);
    return { removed: await remove(env.DB, source) };
  }
  if (typeof text !== "string") throw new HTTPError(400, "text must be a string");
  if (text.length > MAX_TEXT) throw new HTTPError(413, `text is limited to ${MAX_TEXT} characters; split the document`);
  await ensureSchema(env.DB);
  const embedder = embedderFor(env);
  const work = () => upsert(env.DB, source, text, embedder);
  return { changed: embedder ? await viaModel(work) : await work() };
}

async function route(request, env) {
  const path = new URL(request.url).pathname.replace(/\/+$/, "") || "/";
  if (path === "/" || path === "/health") {
    if (request.method !== "GET") throw new HTTPError(405, "use GET");
    return { ok: true, hybrid: !!env.KNOWLEDGE_EMBED_MODEL, model: !!env.KNOWLEDGE_CHAT_MODEL, writable: true };
  }
  if (!["/search", "/ask", "/documents"].includes(path)) throw new HTTPError(404, "not found");
  await authorize(request, env);
  if (path === "/documents") return documents(request, env);
  if (request.method !== "POST") throw new HTTPError(405, "use POST");
  const embedder = embedderFor(env);
  const { question, limit, mode, streaming } = readQuestion(await readBody(request), !!embedder);
  await ensureSchema(env.DB);
  const hits = mode === "hybrid"
    ? await viaModel(() => search(env.DB, question, limit, embedder))
    : await search(env.DB, question, limit);
  if (path === "/search") return { hits };
  const { sources, evidence } = evidenceFor(hits);
  if (streaming) return eventStream(env, question, sources, evidence);
  if (!sources.length) return { answer: NO_MATCH, sources };
  if (!env.KNOWLEDGE_CHAT_MODEL) return { answer: evidence, sources };
  return { answer: await viaModel(() => complete(env, question, evidence)), sources };
}

export default {
  async fetch(request, env) {
    try {
      const result = await route(request, env);
      return result instanceof Response ? result : Response.json(result);
    } catch (error) {
      if (error instanceof HTTPError) return Response.json({ error: error.message }, { status: error.status });
      console.error(error);
      return Response.json({ error: "internal error" }, { status: 500 });
    }
  },
};
