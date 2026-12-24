import { $, el, json, money, planFeatures } from "./common.js";

const { plans, billing } = await json("GET", "/api/config");
$("plans").replaceChildren(...Object.entries(plans).map(([id, plan]) => {
  const price = id === "free" ? "免费" : billing ? money(billing) : "即将开放";
  const unit = id !== "free" && billing ? ` / ${billing.days} 天，不自动续费` : "";
  return el("div", "col-md-6", el("div", "panel p-4 h-100", el("h3", "h5", plan.name),
    el("p", "mb-3", el("span", "price", price), unit),
    el("ul", "mb-0", ...planFeatures(plan).map((text) => el("li", "", text)))));
}));
