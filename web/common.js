export const $ = (id) => document.getElementById(id);

export function el(tag, className = "", ...children) {
  const node = document.createElement(tag);
  node.className = className;
  node.append(...children);
  return node;
}

export async function api(method, path, body, signal) {
  let response;
  try {
    response = await fetch(path, {
      method, signal,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body && JSON.stringify(body),
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("无法连接服务，请检查网络后重试。");
  }
  if (response.ok) return response;
  if (response.status === 401 && !location.pathname.startsWith("/login")) location.assign("/login");
  const { error } = await response.json().catch(() => ({}));
  throw new Error(error ?? `请求失败（${response.status}）`);
}
export const json = async (...args) => (await api(...args)).json();

/** Run work with the button disabled; show failures in #error. */
export async function busy(button, work) {
  $("error").hidden = true;
  if (button.disabled) return;
  button.disabled = true;
  try {
    await work();
  } catch (error) {
    $("error").textContent = error.message;
    $("error").hidden = false;
  } finally {
    button.disabled = false;
  }
}

const count = (n) => (n >= 10000 ? `${n / 10000} 万` : String(n));
export const planFeatures = (plan) => [
  `${plan.knowledge_bases} 个知识库`, `${count(plan.chars)}字符资料`, `每月 ${count(plan.questions)} 次问答`, "API 接入"];
export const money = ({ amount, currency }) =>
  new Intl.NumberFormat("zh-CN", { style: "currency", currency }).format(amount);
