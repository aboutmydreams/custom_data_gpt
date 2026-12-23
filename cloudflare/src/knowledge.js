// D1 port of ../../knowledge_base.py . Keep tokenizing, chunking and
// the evidence format in step with it. Offsets are Unicode code points, as in Python.
const CJK = "\\u3400-\\u9fff\\uf900-\\ufaff\\u3040-\\u30ff";
const WORDS = new RegExp(`[${CJK}]+|(?:(?![${CJK}])[\\p{L}\\p{N}])+`, "gu");
const CJK_START = new RegExp(`^[${CJK}]`, "u");
const CHUNK = 1000;
const OVERLAP = 120;

function terms(text) {
  const out = [];
  for (const [word] of text.normalize("NFKC").toLowerCase().matchAll(WORDS)) {
    if (!CJK_START.test(word)) {
      out.push(word);
      continue;
    }
    out.push(...word);
    for (let i = 0; i < word.length - 1; i++) out.push(word.slice(i, i + 2));
  }
  return out;
}

export async function sha256(text) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

const encode = (vector) => {
  let binary = "";
  for (const byte of new Uint8Array(vector.buffer)) binary += String.fromCharCode(byte);
  return btoa(binary);
};
const decode = (text) => new Float32Array(Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer);

let ready;
export function ensureSchema(db) {
  ready ??= db.batch([
    db.prepare("CREATE TABLE IF NOT EXISTS docs(source TEXT PRIMARY KEY, digest TEXT NOT NULL)"),
    db.prepare(`CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, source TEXT NOT NULL,
      start INTEGER NOT NULL, text TEXT NOT NULL, model TEXT, vec TEXT)`),
    db.prepare("CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source, start)"),
    db.prepare("CREATE VIRTUAL TABLE IF NOT EXISTS terms USING fts5(tokens)"),
  ]).catch((error) => {
    ready = undefined;
    throw error;
  });
  return ready;
}

const erase = (db, source) => [
  db.prepare("DELETE FROM terms WHERE rowid IN (SELECT id FROM chunks WHERE source=?)").bind(source),
  db.prepare("DELETE FROM chunks WHERE source=?").bind(source),
];

/**
 * Insert or replace one source atomically. Returns false for identical content.
 * embedder is { model, embed(texts) } or null; sending a document again after changing the model re-embeds it.
 */
export async function upsert(db, source, text, embedder) {
  const digest = await sha256(`${embedder?.model ?? ""}\0${text}`);
  const old = await db.prepare("SELECT digest FROM docs WHERE source=?").bind(source).first("digest");
  if (old === digest) return false;
  const points = Array.from(text);
  const chunks = [];
  for (let start = 0; start < points.length; start += CHUNK - OVERLAP) {
    const chunk = points.slice(start, start + CHUNK).join("");
    if (chunk.trim()) chunks.push({ start, text: chunk });
    if (start + CHUNK >= points.length) break;
  }
  const tokens = chunks.map((c) => ({ start: c.start, tokens: terms(`${source} ${c.text}`).join(" ") }));
  const vectors = embedder ? await embedder.embed(chunks.map((c) => c.text)) : [];
  const updates = [];
  for (let i = 0; i < vectors.length; i += 32) {
    const rows = vectors.slice(i, i + 32).map((v, n) => ({ start: chunks[i + n].start, vec: encode(v) }));
    updates.push(db.prepare(`UPDATE chunks SET model=?1, vec=j.value->>'vec' FROM json_each(?2) j
      WHERE chunks.source=?3 AND chunks.start=j.value->>'start'`).bind(embedder.model, JSON.stringify(rows), source));
  }
  // One batch is one transaction; json_each keeps the statement count constant.
  await db.batch([
    ...erase(db, source),
    db.prepare("INSERT INTO docs VALUES(?,?) ON CONFLICT(source) DO UPDATE SET digest=excluded.digest")
      .bind(source, digest),
    db.prepare(`INSERT INTO chunks(source,start,text)
      SELECT ?1, value->>'start', value->>'text' FROM json_each(?2)`).bind(source, JSON.stringify(chunks)),
    db.prepare(`INSERT INTO terms(rowid,tokens)
      SELECT c.id, j.value->>'tokens' FROM json_each(?2) j
      JOIN chunks c ON c.source=?1 AND c.start=j.value->>'start'`).bind(source, JSON.stringify(tokens)),
    ...updates,
  ]);
  return true;
}

export async function remove(db, source) {
  const results = await db.batch([
    ...erase(db, source),
    db.prepare("DELETE FROM docs WHERE source=? RETURNING source").bind(source),
  ]);
  return results[2].results.length > 0;
}

async function lexical(db, question, limit) {
  const list = [...new Set(terms(question))].slice(0, 128);
  if (!list.length) return [];
  const { results } = await db.prepare("SELECT rowid AS id FROM terms WHERE terms MATCH ? ORDER BY rank, rowid LIMIT ?")
    .bind(list.map((t) => `"${t}"`).join(" OR "), limit).all();
  return results.map((r) => r.id);
}

/** Exact cosine scan in pages, so memory stays flat; cost grows with the number of chunks. */
async function dense(db, model, query, limit, minSimilarity) {
  let best = [];
  for (let last = 0; ;) {
    const { results } = await db.prepare("SELECT id, vec FROM chunks WHERE id>? AND model=? ORDER BY id LIMIT 500")
      .bind(last, model).all();
    for (const row of results) {
      const vector = decode(row.vec);
      if (vector.length !== query.length) throw new Error("embedding dimension changed; send the documents again");
      let score = 0;
      for (let i = 0; i < query.length; i++) score += vector[i] * query[i];
      if (score >= minSimilarity) best.push({ id: row.id, score });
    }
    best = best.sort((a, b) => b.score - a.score || a.id - b.id).slice(0, limit);
    if (results.length < 500) return best.map((r) => r.id);
    last = results.at(-1).id;
  }
}

/** BM25, fused with dense cosine by reciprocal rank when an embedder is given. */
export async function search(db, question, limit, embedder, minSimilarity = 0.3) {
  const n = Math.max(20, limit * 4);
  const rankings = [await lexical(db, question, n)];
  if (embedder) {
    const [query] = await embedder.embed([question]);
    rankings.push(await dense(db, embedder.model, query, n, minSimilarity));
  }
  const fused = new Map();
  for (const ranking of rankings) {
    ranking.forEach((id, i) => fused.set(id, (fused.get(id) ?? 0) + 1 / (61 + i)));
  }
  const ids = [...fused].sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, limit).map(([id]) => id);
  if (!ids.length) return [];
  const { results } = await db.prepare(`SELECT c.source, c.start, c.text FROM json_each(?) j
    JOIN chunks c ON c.id=j.value ORDER BY j.key`).bind(JSON.stringify(ids)).all();
  return results.map((r) => ({ source: r.source, start: r.start, end: r.start + Array.from(r.text).length, text: r.text }));
}

/** Number the hits and cut them to a hard character budget (labels included). */
export function evidenceFor(hits, budget = 2400) {
  const sources = [];
  const sections = [];
  for (const hit of hits) {
    const prefix = `[${sources.length + 1}] `;
    const available = budget - prefix.length - (sections.length ? 2 : 0);
    if (available < 1) break;
    const excerpt = Array.from(hit.text).slice(0, available);
    const text = excerpt.join("");
    sections.push(prefix + text);
    sources.push({ source: hit.source, start: hit.start, end: hit.start + excerpt.length, text });
    budget = available - excerpt.length;
  }
  return { sources, evidence: sections.join("\n\n") };
}
