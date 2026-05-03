const $ = (sel) => document.querySelector(sel);

const chat = $("#chat");
const form = $("#form");
const input = $("#q");
const sendBtn = $("#send");
const statusEl = $("#status");
const modelName = $("#modelName");
const uploadForm = $("#uploadForm");
const fileInput = $("#file");
const uploadBtn = $("#uploadBtn");
const docName = $("#docName");
const EMPTY_DOC_LABEL = "No documents loaded";

function setStatus(text, kind) {
  statusEl.textContent = text;
  statusEl.classList.remove("ok", "bad");
  if (kind) statusEl.classList.add(kind);
}

function formatNameList(names, limit = 3) {
  const clean = names.map((name) => String(name).trim()).filter(Boolean);
  if (!clean.length) return null;
  if (clean.length <= limit) return clean.join(", ");
  const head = clean.slice(0, limit).join(", ");
  return `${head} +${clean.length - limit} more`;
}

function setDocName(names) {
  let label = EMPTY_DOC_LABEL;
  if (Array.isArray(names)) {
    const formatted = formatNameList(names);
    if (formatted) label = formatted;
  } else if (names && String(names).trim()) {
    label = String(names).trim();
  }
  docName.textContent = label;
  docName.classList.toggle("has", label !== EMPTY_DOC_LABEL);
}

function scrollToBottom() {
  chat.scrollTop = chat.scrollHeight;
}

function addMessage(role, text) {
  const wrap = document.createElement("div");
  wrap.className = `msg ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = role === "user" ? "You" : "Assistant";

  const body = document.createElement("div");
  body.className = "text";
  body.textContent = text;

  bubble.appendChild(meta);
  bubble.appendChild(body);
  wrap.appendChild(bubble);
  chat.appendChild(wrap);
  scrollToBottom();

  return { wrap, bubble, body };
}

async function ping() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data?.ok === false) {
      setStatus("Offline", "bad");
      modelName.textContent = "(not ready)";
      setDocName(null);
      return;
    }
    setStatus("Online", "ok");
    modelName.textContent = data?.model || "(unknown)";
    const names = Array.isArray(data?.documentNames)
      ? data.documentNames
      : data?.documentName || null;
    setDocName(names);
  } catch {
    setStatus("Offline", "bad");
    modelName.textContent = "(server offline)";
    setDocName(null);
  }
}

fileInput.addEventListener("change", () => {
  const files = Array.from(fileInput.files || []);
  if (!files.length) {
    setDocName(null);
    return;
  }
  setDocName(files.map((file) => file.name));
});

uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();

  const files = Array.from(fileInput.files || []);
  if (!files.length) return;

  uploadBtn.disabled = true;
  setStatus("Uploading...", "ok");

  const pending = addMessage(
    "assistant",
    files.length === 1
      ? `Uploading "${files[0].name}"...`
      : `Uploading ${files.length} files...`
  );

  try {
    const fd = new FormData();
    files.forEach((upload) => fd.append("file", upload));

    const res = await fetch("/api/upload", {
      method: "POST",
      body: fd
    });

    const data = await res.json().catch(() => ({}));

    if (!res.ok) {
      const msg = data?.detail || `Upload failed (${res.status})`;
      pending.body.textContent = msg;
      setStatus("Error", "bad");
      return;
    }

    const names = Array.isArray(data?.documentNames)
      ? data.documentNames
      : data?.documentName
      ? [data.documentName]
      : [];
    setDocName(names);
    if (names.length > 1) {
      pending.body.textContent = `Ready. Ask me about ${names.length} documents.`;
    } else if (names.length === 1) {
      pending.body.textContent = `Ready. Ask me about "${names[0]}".`;
    } else {
      pending.body.textContent = "Ready. Ask me about the uploaded documents.";
    }
    setStatus("Online", "ok");
  } catch (err) {
    pending.body.textContent = `Network error: ${err}`;
    setStatus("Offline", "bad");
  } finally {
    uploadBtn.disabled = false;
    fileInput.value = "";
  }
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const question = input.value.trim();
  if (!question) return;

  addMessage("user", question);
  input.value = "";
  input.focus();

  sendBtn.disabled = true;
  setStatus("Thinking...", "ok");

  const pending = addMessage("assistant", "Working on it...");

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question })
    });

    const data = await res.json().catch(() => ({}));

    if (!res.ok) {
      const msg = data?.detail || `Request failed (${res.status})`;
      pending.body.textContent = msg;
      setStatus("Error", "bad");
      return;
    }

    pending.body.textContent = data.answer || "";

    setStatus("Online", "ok");
  } catch (err) {
    pending.body.textContent = `Network error: ${err}`;
    setStatus("Offline", "bad");
  } finally {
    sendBtn.disabled = false;
  }
});

ping();
setInterval(ping, 8000);
