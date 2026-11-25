// Frontend smoke test: runs the real frontend/app.js in jsdom against a LIVE server.
// See README "Frontend smoke test" for the 3-command setup (uses scripts/fake_llm_server.py, no API key needed).
const { JSDOM } = require("jsdom");
const fs = require("fs");
const path = require("path");
const BASE = process.env.UI_BASE || "http://127.0.0.1:8000";
const ROOT = path.resolve(__dirname, "../..");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const results = [];
const check = (name, ok, extra = "") => { results.push(ok); console.log((ok ? "PASS " : "FAIL ") + name + (extra ? "  " + extra : "")); };

(async () => {
  const html = fs.readFileSync(ROOT + "/frontend/index.html", "utf8").replace(/<script src="app.js" defer><\/script>/, "").replace(/<link[^>]+>/g, "");
  const dom = new JSDOM(html, { url: BASE + "/", runScripts: "outside-only", pretendToBeVisual: true });
  const w = dom.window;
  w.fetch = (u, o = {}) => fetch(BASE + u, o);          // same-origin emulation
  w.FormData = FormData; w.File = File; w.Blob = Blob;   // Node's multipart implementation
  w.HTMLElement.prototype.scrollIntoView = function () {};
  w.HTMLFormElement.prototype.requestSubmit = function () { this.dispatchEvent(new w.Event("submit", { cancelable: true, bubbles: true })); };
  const errors = []; w.addEventListener("error", (e) => errors.push(e.message));
  w.eval(fs.readFileSync(ROOT + "/frontend/app.js", "utf8"));
  const $ = (id) => w.document.getElementById(id);
  await sleep(200);

  check("auth view shown when signed out", !$("auth-view").hidden && $("app-view").hidden);
  $("auth-toggle").click();
  check("toggle switches to create-account mode", $("auth-submit").textContent === "Create account");
  $("auth-username").value = "ui.tester"; $("auth-password").value = "short";
  $("auth-form").dispatchEvent(new w.Event("submit", { cancelable: true }));
  await sleep(400);
  check("weak password shows a friendly validation message", !$("auth-error").hidden && /at least 10 characters/.test($("auth-error").textContent), $("auth-error").textContent.slice(0, 60));
  $("auth-password").value = "a-long-demo-password";
  $("auth-form").dispatchEvent(new w.Event("submit", { cancelable: true }));
  await sleep(1500);
  check("registration enters the app", $("auth-view").hidden && !$("app-view").hidden && $("whoami").textContent === "ui.tester");
  check("token kept in sessionStorage only", !!w.sessionStorage.getItem("marginalia.token") && w.localStorage.length === 0);
  check("empty state shown before any upload", !$("empty-state").hidden && $("doc-empty").hidden === false);
  check("Ask button disabled with no ready documents", $("send").disabled === true);

  // upload the sample PDF and the injection sample through the real file input handler
  const input = $("file-input");
  const files = ["sample_report.pdf", "prompt_injection_test.pdf"].map((n) => new File([fs.readFileSync(ROOT + "/sample_docs/" + n)], n, { type: "application/pdf" }));
  Object.defineProperty(input, "files", { value: files, configurable: true });
  input.dispatchEvent(new w.Event("change"));
  for (let i = 0; i < 40 && $("doc-list").querySelectorAll(".dot:not(.processing):not(.failed)").length < 2; i++) await sleep(250);
  const rows = [...$("doc-list").querySelectorAll(".doc")];
  check("both documents listed and ready", rows.length === 2 && rows.every((r) => r.querySelector(".dot") && !r.querySelector(".dot.processing")), rows.map((r) => r.querySelector(".doc-name").textContent + " | " + r.querySelector(".doc-meta").textContent).join(" ; "));
  check("scope label counts selected documents", $("scope-label").textContent === "Searching 2 documents", $("scope-label").textContent);

  // ask a question; answer must render with a page-tab citation built from metadata
  const q = $("question");
  q.value = "What was the revenue growth in 2025?"; q.dispatchEvent(new w.Event("input"));
  check("Ask enabled once there is a question", $("send").disabled === false);
  $("composer").dispatchEvent(new w.Event("submit", { cancelable: true }));
  check("loading state shown while waiting", !!w.document.querySelector(".skeleton"));
  for (let i = 0; i < 40 && w.document.querySelector(".skeleton"); i++) await sleep(250);
  const card = w.document.querySelector(".turn .a");
  check("answer card rendered with grounding badge", card && /Stated in your documents/.test(card.textContent));
  const tab = w.document.querySelector(".ev-tab");
  check("source ledger shows 'page 1' from metadata", tab && tab.textContent.replace(/\s/g, "") === "1page", tab && tab.textContent);
  check("source row names the file and quotes the passage", /sample_report\.pdf/.test(w.document.querySelector(".ev-file").textContent) && /revenue/i.test(w.document.querySelector(".ev-quote").textContent));

  // unrelated question -> 'not found' card, no sources
  q.value = "What is the capital of France?"; q.dispatchEvent(new w.Event("input"));
  $("composer").dispatchEvent(new w.Event("submit", { cancelable: true }));
  for (let i = 0; i < 40 && w.document.querySelectorAll(".turn").length < 2 || w.document.querySelector(".skeleton"); i++) await sleep(250);
  const miss = w.document.querySelectorAll(".turn .a")[1];
  check("unsupported question renders the not-found state", miss && miss.classList.contains("miss") && /couldn't find enough information/.test(miss.textContent) && !miss.querySelector(".ledger"));

  // XSS: a hostile document name / answer text must never become markup
  const evil = new File(["Notes about the <img src=x onerror=alert(1)> launch and the budget plan for next quarter."], "evil<img src=x onerror=alert(1)>.txt", { type: "text/plain" });
  Object.defineProperty(input, "files", { value: [evil], configurable: true });
  input.dispatchEvent(new w.Event("change"));
  await sleep(2500);
  check("no injected elements were created from document/file names", w.document.querySelectorAll("img").length === 0);

  // delete requires a confirming second click
  const del = $("doc-list").querySelector(".doc-del");
  del.click(); check("first click arms delete (no request yet)", del.classList.contains("confirm"));
  const before = $("doc-list").querySelectorAll(".doc").length;
  del.click(); await sleep(1200);
  check("second click deletes the document", $("doc-list").querySelectorAll(".doc").length === before - 1);

  $("logout").click();
  check("sign out clears token and returns to auth view", !$("auth-view").hidden && w.sessionStorage.getItem("marginalia.token") === null && w.document.querySelectorAll(".turn").length === 0);
  check("no uncaught JS errors during the session", errors.length === 0, errors.join("; "));
  const failed = results.filter((r) => !r).length;
  console.log(`\n${results.length - failed}/${results.length} UI checks passed`);
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.error("UI TEST CRASHED", e); process.exit(2); });
