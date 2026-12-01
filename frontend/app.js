/* Marginalia - vanilla JS client for the Secure Document RAG API.
 *
 * Security notes:
 *  - This file contains NO secrets. It only talks to the backend API; LLM/embedding keys exist server-side only.
 *  - All dynamic content (answers, file names, document snippets) is inserted with textContent / text nodes,
 *    never innerHTML, so text coming out of an uploaded document cannot become executable markup.
 *  - The JWT lives in sessionStorage (cleared when the tab closes) and is sent in the Authorization header.
 */
(() => {
  "use strict";

  const API_BASE = ((document.querySelector('meta[name="api-base"]') || {}).content || "").replace(/\/$/, "");
  const TOKEN_KEY = "marginalia.token";
  const $ = (id) => document.getElementById(id);
  const ICONS = {
    upload: "M12 16V4m0 0L7 9m5-5 5 5M4 20h16",
    trash: "M4 7h16M10 11v6m4-6v6M6 7l1 13h10l1-13M9 7V4h6v3",
    close: "M6 6l12 12M18 6L6 18",
  };

  const state = { token: readToken(), user: null, docs: [], deselected: new Set(), pollTimer: null, busy: false, mode: "login" };

  class ApiError extends Error {
    constructor(code, message, status, details = null) { super(message); this.code = code; this.status = status; this.details = details; }
  }

  function readToken() { try { return sessionStorage.getItem(TOKEN_KEY); } catch { return null; } }
  function storeToken(t) { try { t ? sessionStorage.setItem(TOKEN_KEY, t) : sessionStorage.removeItem(TOKEN_KEY); } catch { /* storage unavailable */ } }

  /* ---------- tiny DOM helpers (no innerHTML anywhere) ---------- */
  function h(tag, props = {}, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : String(v));
    }
    for (const kid of kids.flat()) if (kid != null) el.append(kid);
    return el;
  }
  function icon(name) {
    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    for (const [k, v] of Object.entries({ viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": "1.8", "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" })) svg.setAttribute(k, v);
    const path = document.createElementNS(NS, "path");
    path.setAttribute("d", ICONS[name]);
    svg.append(path);
    return svg;
  }

  /* ---------- API ---------- */
  async function api(path, { method = "GET", json, form } = {}) {
    const headers = {};
    if (state.token) headers.Authorization = "Bearer " + state.token;
    let body;
    if (json !== undefined) { headers["Content-Type"] = "application/json"; body = JSON.stringify(json); }
    else if (form) body = form;
    let res;
    try { res = await fetch(API_BASE + path, { method, headers, body }); }
    catch { throw new ApiError("network", "Can't reach the server. Check your connection and try again.", 0); }
    let data = null;
    try { data = await res.json(); } catch { /* non-JSON body */ }
    if (!res.ok) {
      const err = (data && data.error) || {};
      const detail = data && typeof data.detail === "string" ? data.detail : "";
      if (res.status === 401 && state.token) { signOut("Your session ended. Sign in again to continue."); }
      throw new ApiError(err.code || "error", err.message || detail || "Something went wrong. Please try again.", res.status, err.details || null);
    }
    return data;
  }

  /* ---------- toasts / banner ---------- */
  function toast(message, isError = false) {
    const el = h("div", { class: "toast" + (isError ? " error" : ""), text: message });
    $("toasts").append(el);
    setTimeout(() => el.remove(), 5000);
  }
  function setBanner(message) { const b = $("banner"); b.hidden = !message; b.textContent = message || ""; }

  /* ---------- auth ---------- */
  function showAuth(message) {
    $("app-view").hidden = true; $("auth-view").hidden = false;
    const err = $("auth-error"); err.hidden = !message; err.textContent = message || "";
    $("auth-username").focus();
  }
  function setMode(mode) {
    state.mode = mode;
    const reg = mode === "register";
    $("auth-submit").textContent = reg ? "Create account" : "Sign in";
    $("auth-toggle").textContent = reg ? "Already have an account? Sign in" : "New here? Create an account";
    $("auth-hint").hidden = !reg;
    $("auth-password").autocomplete = reg ? "new-password" : "current-password";
    $("auth-error").hidden = true;
  }
  async function submitAuth(ev) {
    ev.preventDefault();
    const username = $("auth-username").value.trim(), password = $("auth-password").value;
    const btn = $("auth-submit"); btn.disabled = true;
    try {
      const data = await api("/api/auth/" + state.mode, { method: "POST", json: { username, password } });
      state.token = data.access_token; state.user = data.user; storeToken(state.token);
      $("auth-password").value = "";
      await enterApp();
    } catch (e) {
      let msg = e.message;
      if (e.code === "VALIDATION_ERROR") {
        msg = state.mode === "register"
          ? "Use a username of 3 to 32 letters, numbers, dots, dashes or underscores, and a password of at least 10 characters."
          : "Enter both your username and password.";
      }
      const el = $("auth-error"); el.hidden = false; el.textContent = msg;
    } finally { btn.disabled = false; }
  }
  function signOut(message) {
    state.token = null; state.user = null; state.docs = []; state.deselected.clear();
    storeToken(null); clearTimeout(state.pollTimer);
    $("thread").querySelectorAll(".turn").forEach((n) => n.remove());
    $("empty-state").hidden = false; setBanner(null);
    showAuth(typeof message === "string" ? message : "");
  }

  /* ---------- documents ---------- */
  const readyDocs = () => state.docs.filter((d) => d.status === "ready");
  const selectedIds = () => readyDocs().filter((d) => !state.deselected.has(d.id)).map((d) => d.id);

  async function loadDocs() {
    try { state.docs = (await api("/api/documents")).documents; }
    catch (e) { if (e.status !== 401) toast(e.message, true); return; }
    renderDocs(); updateScope(); updateSend();
    clearTimeout(state.pollTimer);
    if (state.docs.some((d) => d.status === "processing")) state.pollTimer = setTimeout(loadDocs, 1500);
  }

  function renderDocs() {
    const list = $("doc-list"); list.replaceChildren();
    $("doc-empty").hidden = state.docs.length > 0;
    for (const doc of state.docs) {
      const ready = doc.status === "ready";
      const check = h("input", { type: "checkbox", "aria-label": "Include " + doc.filename + " in search", disabled: !ready,
        onchange: (ev) => { ev.target.checked ? state.deselected.delete(doc.id) : state.deselected.add(doc.id); updateScope(); updateSend(); } });
      check.checked = ready && !state.deselected.has(doc.id);

      let meta;
      if (doc.status === "processing") meta = [h("span", { class: "dot processing" }), "Processing…"];
      else if (doc.status === "failed") meta = [h("span", { class: "dot failed" }), h("span", { class: "err", text: doc.error || "Processing failed." })];
      else meta = [h("span", { class: "dot" }), doc.pages ? `${doc.pages} ${doc.pages === 1 ? "page" : "pages"}` : "Text file", " · ", `${doc.chunks} passages`];

      const del = h("button", { class: "icon-btn doc-del", type: "button", "aria-label": "Delete " + doc.filename }, icon("trash"));
      let armed = null;
      del.addEventListener("click", async () => {
        if (!armed) {
          del.replaceChildren("Confirm"); del.classList.add("confirm"); del.setAttribute("aria-label", "Confirm delete " + doc.filename);
          armed = setTimeout(() => { armed = null; del.classList.remove("confirm"); del.setAttribute("aria-label", "Delete " + doc.filename); del.replaceChildren(icon("trash")); }, 3000);
          return;
        }
        clearTimeout(armed); del.disabled = true;
        try { await api("/api/documents/" + encodeURIComponent(doc.id), { method: "DELETE" }); state.deselected.delete(doc.id); toast("Deleted " + doc.filename); }
        catch (e) { toast(e.message, true); }
        await loadDocs();
      });

      list.append(h("li", { class: "doc" }, check,
        h("div", { style: null }, h("div", { class: "doc-name", text: doc.filename, title: doc.filename }), h("div", { class: "doc-meta" }, meta)),
        del));
    }
  }

  async function uploadFiles(files) {
    const dz = $("dropzone"), title = $("dz-title");
    dz.classList.add("uploading"); dz.setAttribute("aria-busy", "true");
    try {
      for (const file of files) {
        if (title) title.textContent = "Uploading " + file.name + "…";
        const form = new FormData(); form.append("file", file, file.name);
        try { await api("/api/documents/upload", { method: "POST", form }); toast("Uploaded " + file.name + ". Reading it now…"); }
        catch (e) { toast(file.name + ": " + e.message, true); }
        await loadDocs();
      }
    } finally {
      dz.classList.remove("uploading"); dz.removeAttribute("aria-busy");
      if (title) title.textContent = "Add a document";
    }
  }

  function updateScope() {
    const n = selectedIds().length;
    $("scope-label").textContent = readyDocs().length === 0 ? "No documents ready yet" : n === 0 ? "No documents selected" : `Searching ${n} ${n === 1 ? "document" : "documents"}`;
    const hasAny = state.docs.length > 0;
    $("empty-body").textContent = hasAny
      ? "Pick the documents to search in your library, then ask a question. Answers cite the page they came from."
      : "Upload a PDF, then ask a question. Every answer comes only from your documents and lists the exact page it was found on.";
    $("question").placeholder = readyDocs().length ? "Ask something your documents can answer" : "Upload a document to start asking";
  }

  /* ---------- asking ---------- */
  function updateSend() { $("send").disabled = state.busy || !$("question").value.trim() || selectedIds().length === 0; }

  function loadingCard() {
    return h("div", { class: "a", "aria-busy": "true" }, h("div", { class: "reading", text: "Searching your documents…" }),
      h("div", { class: "skeleton" }, h("i"), h("i"), h("i")));
  }

  function ledger(sources) {
    const items = sources.map((src) => {
      const [label, ...rest] = src.location.split(" ");
      const pct = Math.round(Math.max(0, Math.min(1, src.score)) * 100);
      const fill = h("i"); fill.style.width = pct + "%";
      const quote = h("p", { class: "ev-quote", text: src.snippet, title: "Click to expand" });
      const expandBtn = h("button", { class: "ev-expand", type: "button", text: "Expand", "aria-expanded": "false" });
      const toggleExpand = () => {
        const open = quote.classList.toggle("open");
        expandBtn.setAttribute("aria-expanded", String(open));
        expandBtn.textContent = open ? "Collapse" : "Expand";
      };
      quote.addEventListener("click", toggleExpand);
      expandBtn.addEventListener("click", toggleExpand);
      return h("li", { class: "ev", "aria-label": `${src.document}, ${src.location}` },
        h("div", { class: "ev-tab" }, h("b", { text: rest.join(" ") || "·" }), h("span", { text: label.toLowerCase() })),
        h("div", { class: "ev-body" },
          h("div", { class: "ev-top" }, h("span", { class: "ev-file", text: src.document, title: src.document }),
            h("div", { class: "ev-meta-right" }, expandBtn,
              h("div", { class: "meter", role: "img", "aria-label": "Relevance " + pct + "%", title: "Relevance " + pct + "%" }, fill))),
          quote));
    });
    return [h("div", { class: "ledger-title", text: sources.length === 1 ? "Source" : `Sources (${sources.length})` }), h("ul", { class: "ledger" }, items)];
  }

  const MISS_HINTS = {
    no_documents: "Upload a document first, then ask again.",
    low_relevance: "Nothing in the selected documents matched closely. Try rephrasing, or check that the right documents are selected.",
    unsupported: "The passages found didn't contain a clear answer.",
    unverifiable: "An answer couldn't be tied to a specific passage, so it was withheld. Try asking more specifically.",
    blocked: "That answer was withheld for safety. Try rephrasing your question.",
  };

  function answerCard(res) {
    if (!res.answered) {
      return h("div", { class: "a miss" }, h("div", { class: "badge none" }, h("i"), "Not found in your documents"),
        h("p", { class: "a-text", text: res.answer }), h("p", { class: "a-hint", text: MISS_HINTS[res.reason] || "" }));
    }
    const inferred = res.grounding === "inferred";
    return h("div", { class: "a" },
      h("div", { class: "badge" + (inferred ? " inferred" : "") }, h("i"), inferred ? "Inferred from your documents. Check the sources." : "Stated in your documents"),
      h("p", { class: "a-text", text: res.answer }), ledger(res.sources));
  }

  async function ask(question) {
    if (state.busy) return;
    const ids = selectedIds();
    if (!ids.length) { setBanner("Select at least one ready document to search."); return; }
    setBanner(null); state.busy = true; updateSend();
    $("empty-state").hidden = true;
    const loading = loadingCard();
    const turn = h("div", { class: "turn" }, h("div", { class: "q", text: question }), loading);
    $("thread").append(turn); turn.scrollIntoView({ block: "end" });
    const payload = { question };
    if (ids.length < readyDocs().length) payload.document_ids = ids;  // omit = search everything the user owns
    try { loading.replaceWith(answerCard(await api("/api/query", { method: "POST", json: payload }))); }
    catch (e) {
      loading.replaceWith(h("div", { class: "a miss", role: "alert" }, h("div", { class: "badge none" }, h("i"), "Couldn't get an answer"), h("p", { class: "a-text", text: e.message })));
    } finally { state.busy = false; updateSend(); turn.scrollIntoView({ block: "end" }); }
  }

  /* ---------- wiring ---------- */
  async function enterApp() {
    $("auth-view").hidden = true; $("app-view").hidden = false;
    $("whoami").textContent = state.user ? state.user.username : "";
    await loadDocs(); $("question").focus();
  }

  function init() {
    $("dz-icon").append(icon("upload"));
    $("rail-close").append(icon("close"));
    $("auth-form").addEventListener("submit", submitAuth);
    $("auth-toggle").addEventListener("click", () => setMode(state.mode === "login" ? "register" : "login"));
    $("logout").addEventListener("click", () => signOut(""));
    $("rail-open").addEventListener("click", () => $("rail").classList.add("open"));
    $("rail-close").addEventListener("click", () => $("rail").classList.remove("open"));
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("rail").classList.remove("open"); });

    const dz = $("dropzone"), input = $("file-input");
    dz.addEventListener("click", () => input.click());
    dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("over"));
    dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("over"); if (e.dataTransfer.files.length) uploadFiles([...e.dataTransfer.files]); });
    input.addEventListener("change", () => { if (input.files.length) uploadFiles([...input.files]); input.value = ""; });

    const q = $("question");
    q.addEventListener("input", () => { q.style.height = "auto"; q.style.height = Math.min(q.scrollHeight, 160) + "px"; updateSend(); });
    q.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("composer").requestSubmit(); } });
    $("composer").addEventListener("submit", (e) => {
      e.preventDefault();
      const text = q.value.trim();
      if (!text) return;
      q.value = ""; q.style.height = "auto"; updateSend();
      ask(text);
    });

    setMode("login");
    if (state.token) {
      api("/api/auth/me").then((u) => { state.user = u; return enterApp(); }).catch((e) => { if (state.token) signOut(e && e.code === "network" ? e.message : ""); });
    } else showAuth("");
  }

  document.addEventListener("DOMContentLoaded", init);
})();
