import { $, api, busy, json } from "./common.js";

fetch("/api/me").then((response) => response.ok && location.replace("/app"), () => {});
json("GET", "/api/config").then((config) => { $("d1v").hidden = !config.d1v; }, () => {});
const failed = new URLSearchParams(location.search).get("error");
if (failed) {
  $("error").textContent = failed;
  $("error").hidden = false;
  history.replaceState(null, "", "/login");
}

function show(step) {
  $("d1v").classList.toggle("d-none", step === "code");
  $("email-form").hidden = step !== "email";
  $("code-form").hidden = step !== "code";
  $(step).focus();
}

let timer;
function countdown(seconds) {
  clearInterval(timer);
  const tick = () => {
    $("resend").disabled = seconds > 0;
    $("resend").textContent = seconds > 0 ? `${seconds} 秒后可重新发送` : "重新发送";
    if (seconds-- <= 0) clearInterval(timer);
  };
  tick();
  timer = setInterval(tick, 1000);
}

async function send() {
  await api("POST", "/api/auth/email/start", { email: $("email").value });
  $("sent-to").textContent = $("email").value;
  $("code").value = "";
  show("code");
}

$("email-form").addEventListener("submit", (event) => {
  event.preventDefault();
  busy($("email-form").querySelector("button"), async () => {
    await send();
    countdown(60);
  });
});
$("resend").addEventListener("click", async () => {
  let sent = false;
  await busy($("resend"), async () => { await send(); sent = true; });
  if (sent) countdown(60);
});
$("code-form").addEventListener("submit", (event) => {
  event.preventDefault();
  busy($("code-form").querySelector("button"), async () => {
    try {
      await api("POST", "/api/auth/email/verify", { email: $("email").value, code: $("code").value });
    } catch (error) {
      $("code").select();
      throw error;
    }
    location.replace("/app");
  });
});
// Submit as soon as the sixth digit is typed, pasted or autofilled.
$("code").addEventListener("input", () => {
  $("code").value = $("code").value.replace(/\D/g, "");
  if ($("code").value.length === 6) $("code-form").requestSubmit();
});
$("back").addEventListener("click", () => show("email"));
