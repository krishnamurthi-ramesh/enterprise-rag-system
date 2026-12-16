const PROVIDER_DEFAULTS = {
  gemini: "gemini-3.5-flash-lite",
  extractive: "extractive-grounded-v1",
  ollama: "llama2",
  openai: "gpt-4o-mini",
  openai_compatible: "llama-3.1-8b-instant",
};

const state = {
  chatHistory: [],
  lastEvalPayload: null,
  lastHealth: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return "--";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function toast(message, isError = false) {
  const stack = $("toastStack");
  const el = document.createElement("div");
  el.className = `toast${isError ? " error" : ""}`;
  el.textContent = message;
  stack.appendChild(el);
  setTimeout(() => {
    el.remove();
  }, 4200);
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  const text = await resp.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text || resp.statusText };
  }
  if (!resp.ok) {
    throw new Error(data.detail || `HTTP ${resp.status}`);
  }
  return data;
}

function formatAnswerWithCitations(answer) {
  const safe = escapeHtml(answer || "");
  const withCitations = safe.replace(/\[([^\]]+)\]/g, '<span class="citation-tag">[$1]</span>');
  return withCitations
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/^- (.+)$/gm, "<li>$1</li>")
    .replace(/(<li>.*<\/li>)/gs, "<ul>$1</ul>");
}

/* Navigation Tabs */
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".view-section").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `tab-${tab}`);
    });
  });
});

/* Sync Control Readouts */
$("topKInput").addEventListener("input", (e) => {
  $("topKVal").textContent = e.target.value;
});
$("tempInput").addEventListener("input", (e) => {
  $("tempVal").textContent = Number(e.target.value).toFixed(2);
});
$("thresholdInput").addEventListener("input", (e) => {
  const v = Number(e.target.value);
  $("thresholdVal").textContent = v <= 0 ? "Off" : v.toFixed(2);
});
$("providerSelect").addEventListener("change", (e) => {
  const prov = e.target.value;
  $("modelInput").value = PROVIDER_DEFAULTS[prov] || "";
  $("kpiProvider").textContent = prov.toUpperCase();
  $("kpiModel").textContent = $("modelInput").value || "--";
});
$("searchModeSelect").addEventListener("change", (e) => {
  $("kpiMode").textContent = e.target.value.toUpperCase();
});

/* Health & KPI Refresh */
async function loadHealth(syncControls = false) {
  try {
    const data = await apiJson("/health");
    state.lastHealth = data;
    const stats = data.index_stats || {};
    $("kpiDocs").textContent = stats.num_sources ?? 0;
    $("kpiChunks").textContent = stats.num_chunks ?? 0;
    $("kpiEmbedder").textContent = (stats.embedding_model || "all-MiniLM-L6-v2").split("/").pop();

    const llm = data.llm || {};
    if (syncControls) {
      if (llm.provider) $("providerSelect").value = llm.provider;
      if (llm.model) $("modelInput").value = llm.model;
      if (data.retrieval?.search_mode) $("searchModeSelect").value = data.retrieval.search_mode;
      if (data.retrieval?.top_k) {
        $("topKInput").value = data.retrieval.top_k;
        $("topKVal").textContent = data.retrieval.top_k;
      }
    }

    $("kpiMode").textContent = ($("searchModeSelect").value || "hybrid").toUpperCase();
    $("kpiProvider").textContent = ($("providerSelect").value || llm.provider || "extractive").toUpperCase();
    $("kpiModel").textContent = $("modelInput").value || llm.model || "--";

    const pill = $("healthPill");
    pill.classList.remove("offline");
    $("healthText").textContent = data.gemini_configured ? "Online • Gemini Key Loaded" : "Online • Local Mode";

    const gemBadge = $("geminiBadge");
    if (data.gemini_configured) {
      gemBadge.textContent = "Gemini Ready";
      gemBadge.className = "badge emerald";
    } else {
      gemBadge.textContent = "No Gemini Key";
      gemBadge.className = "badge";
    }

    $("healthJsonBox").textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    $("healthPill").classList.add("offline");
    $("healthText").textContent = "API Offline";
    $("healthJsonBox").textContent = `Error: ${err.message}`;
  }
}

/* Chat & Retrieval */
function renderEvidence(retrieved) {
  const list = $("evidenceList");
  $("evidenceCount").textContent = `${retrieved.length} chunk${retrieved.length === 1 ? "" : "s"}`;
  if (!retrieved.length) {
    list.innerHTML = '<p class="chunk-text">No chunks matched above the threshold.</p>';
    return;
  }

  list.innerHTML = retrieved
    .map((item, idx) => {
      const md = item.metadata || {};
      const src = escapeHtml(md.source || "unknown");
      const page = md.page ? `p.${md.page}` : "no page";
      const pct = Math.max(0, Math.min(100, Math.round((item.score || 0) * 100)));
      return `
        <article class="glass-soft chunk-card">
          <div class="chunk-head">
            <span class="chunk-source">#${idx + 1} • ${src} (${page})</span>
            <span class="badge cyan">Hybrid ${(item.score ?? 0).toFixed(3)}</span>
          </div>
          <div class="score-bar-track"><div class="score-bar-fill" style="width:${pct}%"></div></div>
          <div style="display:flex; gap:6px; flex-wrap:wrap;">
            <span class="badge">Dense ${(item.dense_score ?? 0).toFixed(3)}</span>
            <span class="badge">BM25 ${(item.lexical_score ?? 0).toFixed(3)}</span>
            <span class="badge">Chunk ${md.chunk_id ?? 0}</span>
          </div>
          <p class="chunk-text">${escapeHtml(item.text)}</p>
        </article>
      `;
    })
    .join("");
}

function appendMessage(role, content, metrics = null) {
  const thread = $("chatThread");
  const empty = thread.querySelector(".chat-empty");
  if (empty) empty.remove();

  const card = document.createElement("div");
  card.className = `msg-bubble ${role === "user" ? "msg-user" : "msg-assistant"}`;

  const who = role === "user" ? "You" : `Assistant (${metrics?.provider || "rag"} • ${metrics?.model || ""})`;
  const bodyHtml = role === "user" ? escapeHtml(content) : formatAnswerWithCitations(content);

  let telemetryHtml = "";
  if (metrics) {
    const routeLabel = metrics.route ? `Route ${escapeHtml(metrics.route)}` : "RAG";
    const guardBadge = metrics.guardrail_triggered
      ? '<span class="badge" style="border-color:rgba(248,113,113,0.45);color:#fecaca;background:rgba(239,68,68,0.16);">Guardrail Blocked</span>'
      : '<span class="badge emerald">Guardrails OK</span>';
    telemetryHtml = `
      <div class="telemetry-row">
        <span class="badge violet">${routeLabel}</span>
        ${guardBadge}
        <span class="badge cyan">Retrieval ${metrics.retrieval_ms} ms</span>
        <span class="badge violet">Generation ${metrics.generation_ms} ms</span>
        <span class="badge emerald">Total ${metrics.total_ms} ms</span>
        <span class="badge">${metrics.num_retrieved} chunks (${escapeHtml(metrics.search_mode)})</span>
      </div>
    `;
  }

  card.innerHTML = `
    <div class="msg-meta"><span>${escapeHtml(who)}</span></div>
    <div class="msg-body">${bodyHtml}</div>
    ${telemetryHtml}
  `;
  thread.appendChild(card);
  thread.scrollTop = thread.scrollHeight;
}

async function submitQuestion(question) {
  const q = question.trim();
  if (!q) return;

  const btn = $("askSubmitBtn");
  btn.disabled = true;
  btn.textContent = "Thinking...";

  appendMessage("user", q);
  $("questionInput").value = "";

  const thresholdRaw = Number($("thresholdInput").value);
  const payload = {
    question: q,
    top_k: Number($("topKInput").value),
    search_mode: $("searchModeSelect").value,
    score_threshold: thresholdRaw > 0 ? thresholdRaw : null,
    provider: $("providerSelect").value,
    model: $("modelInput").value.trim() || null,
    temperature: Number($("tempInput").value),
    chat_history: state.chatHistory,
    use_router: $("useRouterCheck") ? $("useRouterCheck").checked : true,
  };

  try {
    const res = await apiJson("/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    appendMessage("assistant", res.answer, res.metrics);
    renderEvidence(res.retrieved || []);
    state.chatHistory.push({ role: "user", content: q });
    state.chatHistory.push({ role: "assistant", content: res.answer });
  } catch (err) {
    appendMessage("assistant", `Error: ${err.message}`);
    toast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Ask RAG";
  }
}

$("askForm").addEventListener("submit", (e) => {
  e.preventDefault();
  submitQuestion($("questionInput").value);
});

document.querySelectorAll(".chip-btn").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("questionInput").value = chip.dataset.prompt;
    submitQuestion(chip.dataset.prompt);
  });
});

$("clearChatBtn").addEventListener("click", () => {
  state.chatHistory = [];
  $("chatThread").innerHTML = `
    <div class="chat-empty">
      <h3>Ask across your indexed enterprise documents</h3>
      <p>Every response combines dense semantic similarity + lexical BM25 ranking with Reciprocal Rank Fusion and inline source citations.</p>
    </div>
  `;
  $("evidenceList").innerHTML = '<p class="chunk-text">Submit a query to inspect chunk-level hybrid, dense, and BM25 relevance scores.</p>';
  $("evidenceCount").textContent = "0 chunks";
});

/* Knowledge Base */
async function loadDocuments() {
  const tbody = $("docsTableBody");
  try {
    const data = await apiJson("/documents");
    const docs = data.documents || [];
    const uniqueIndexed = data.index_stats?.unique_sources || [];
    $("kpiDocs").textContent = Math.max(docs.length, uniqueIndexed.length);
    if (data.index_stats) {
      $("kpiChunks").textContent = data.index_stats.num_chunks ?? 0;
    }

    if (!docs.length && !uniqueIndexed.length) {
      tbody.innerHTML = '<tr><td colspan="4" class="chunk-text">No documents uploaded yet.</td></tr>';
      return;
    }

    if (!docs.length && uniqueIndexed.length) {
      tbody.innerHTML = uniqueIndexed
        .map(
          (src) => `
          <tr>
            <td><strong>${escapeHtml(src)}</strong></td>
            <td><span class="badge emerald">Pre-indexed</span></td>
            <td>${data.index_stats?.num_chunks ?? 0} chunks</td>
            <td><span class="chunk-text">Seeded knowledge base</span></td>
          </tr>
        `
        )
        .join("");
      return;
    }

    tbody.innerHTML = docs
      .map(
        (d) => `
        <tr>
          <td><strong>${escapeHtml(d.source)}</strong></td>
          <td><span class="badge">${escapeHtml(d.extension)}</span></td>
          <td>${formatBytes(d.size_bytes)}</td>
          <td><button class="btn btn-danger del-doc-btn" data-name="${escapeHtml(d.source)}" type="button">Delete</button></td>
        </tr>
      `
      )
      .join("");

    document.querySelectorAll(".del-doc-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const name = btn.dataset.name;
        try {
          await apiJson(`/documents/${encodeURIComponent(name)}`, { method: "DELETE" });
          toast(`Deleted ${name}. Rebuild index to refresh search.`);
          await loadDocuments();
          await loadHealth();
        } catch (err) {
          toast(err.message, true);
        }
      });
    });
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="4" class="chunk-text">Failed to load documents: ${escapeHtml(err.message)}</td></tr>`;
  }
}

async function uploadFiles(files) {
  if (!files || !files.length) return;
  const form = new FormData();
  for (const file of files) {
    form.append("files", file);
  }
  try {
    const res = await apiJson("/documents/upload", { method: "POST", body: form });
    toast(`Uploaded ${res.count} file(s). Click 'Process & Rebuild Index' to index them.`);
    await loadDocuments();
  } catch (err) {
    toast(`Upload failed: ${err.message}`, true);
  }
}

const dropzone = $("dropzone");
const fileInput = $("fileInput");
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") fileInput.click();
});
fileInput.addEventListener("change", (e) => uploadFiles(e.target.files));
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  uploadFiles(e.dataTransfer.files);
});

$("refreshDocsBtn").addEventListener("click", loadDocuments);

$("rebuildIndexBtn").addEventListener("click", async () => {
  const btn = $("rebuildIndexBtn");
  btn.disabled = true;
  btn.textContent = "Indexing...";
  $("ingestStatusText").textContent = "Processing documents and embedding chunks...";
  try {
    const res = await apiJson("/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        chunk_size: Number($("chunkSizeInput").value),
        chunk_overlap: Number($("chunkOverlapInput").value),
      }),
    });
    $("ingestStatusText").textContent = `Indexed ${res.num_chunks} chunks across ${res.index_stats?.num_sources ?? 0} source(s) in ${res.duration_s}s.`;
    toast(`Vector index rebuilt (${res.num_chunks} chunks in ${res.duration_s}s)`);
    await loadHealth();
  } catch (err) {
    $("ingestStatusText").textContent = `Error: ${err.message}`;
    toast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Process & Rebuild Index";
  }
});

/* Evaluation Lab */
function renderBarGroup(containerId, summaryObj, keys, emerald = false) {
  const el = $(containerId);
  if (!summaryObj) {
    el.innerHTML = '<p class="chunk-text">Not computed in this run.</p>';
    return;
  }
  el.innerHTML = keys
    .filter((k) => summaryObj[k] !== undefined)
    .map((k) => {
      const val = Number(summaryObj[k]);
      const pct = Math.max(0, Math.min(100, Math.round(val * 100)));
      return `
        <div class="bar-row">
          <span>${escapeHtml(k)}</span>
          <div class="bar-track"><div class="bar-fill${emerald ? " emerald" : ""}" style="width:${pct}%"></div></div>
          <strong>${val.toFixed(3)}</strong>
        </div>
      `;
    })
    .join("");
}

async function loadDataset() {
  try {
    const data = await apiJson("/evaluate/dataset");
    const items = data.items || [];
    $("datasetCount").textContent = items.length;
    const container = $("datasetPreview");
    if (!items.length) {
      container.innerHTML = '<p class="chunk-text">No dataset cases found.</p>';
      return;
    }
    container.innerHTML = items
      .map(
        (it, i) => `
        <div class="glass-soft" style="padding:10px 12px;">
          <div style="font-size:0.82rem; font-weight:600;">${i + 1}. ${escapeHtml(it.question)}</div>
          <div class="chunk-text" style="margin-top:4px;">Sources: ${escapeHtml((it.relevant_sources || []).join(", "))}</div>
        </div>
      `
      )
      .join("");
  } catch (err) {
    $("datasetPreview").innerHTML = `<p class="chunk-text">${escapeHtml(err.message)}</p>`;
  }
}

$("addDatasetForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("evalQInput").value.trim();
  const src = $("evalSrcInput").value.trim();
  const gt = $("evalGtInput").value.trim();
  if (!q || !src) return;
  try {
    await apiJson("/evaluate/dataset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: q,
        relevant_sources: src.split(",").map((s) => s.trim()).filter(Boolean),
        ground_truth: gt,
      }),
    });
    $("evalQInput").value = "";
    $("evalGtInput").value = "";
    toast("Added benchmark case to dataset.json");
    await loadDataset();
  } catch (err) {
    toast(err.message, true);
  }
});

$("runEvalBtn").addEventListener("click", async () => {
  const btn = $("runEvalBtn");
  btn.disabled = true;
  btn.textContent = "Evaluating...";
  try {
    const res = await apiJson("/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        top_k: Number($("topKInput").value),
        search_mode: $("searchModeSelect").value,
        provider: $("providerSelect").value,
        model: $("modelInput").value.trim() || null,
        include_answer_quality: $("includeAnsEval").checked,
      }),
    });
    state.lastEvalPayload = res;
    $("exportEvalBtn").disabled = false;

    renderBarGroup("retBars", res.retrieval_summary, ["Recall@1", "Recall@3", "Recall@5", "HitRate@5", "MRR", "NDCG@5", "Precision@5"]);
    if (res.answer_quality_summary) {
      renderBarGroup("ansBars", res.answer_quality_summary, ["Context_Relevance", "Answer_Relevance", "Faithfulness", "Answer_Correctness", "Citation_Accuracy"], true);
    } else if (res.answer_quality_error) {
      $("ansBars").innerHTML = `<p class="chunk-text">Answer eval error: ${escapeHtml(res.answer_quality_error)}</p>`;
    } else {
      renderBarGroup("ansBars", null, []);
    }

    const retRows = res.retrieval_results || [];
    const ansRows = res.answer_quality_results || [];
    const tbody = $("evalTableBody");
    tbody.innerHTML = retRows
      .map((r, i) => {
        const a = ansRows[i] || {};
        return `
          <tr>
            <td>${escapeHtml(r.question)}</td>
            <td>${Number(r["Recall@5"] ?? 0).toFixed(2)}</td>
            <td>${Number(r.MRR ?? 0).toFixed(2)}</td>
            <td>${Number(r["NDCG@5"] ?? 0).toFixed(2)}</td>
            <td>${a.Faithfulness !== undefined ? Number(a.Faithfulness).toFixed(2) : "--"}</td>
            <td>${a.Answer_Correctness !== undefined ? Number(a.Answer_Correctness).toFixed(2) : "--"}</td>
            <td>${a.Citation_Accuracy !== undefined ? Number(a.Citation_Accuracy).toFixed(2) : "--"}</td>
          </tr>
        `;
      })
      .join("");
    toast("Benchmark complete!");
  } catch (err) {
    toast(`Evaluation failed: ${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Full Benchmark";
  }
});

$("exportEvalBtn").addEventListener("click", () => {
  if (!state.lastEvalPayload) return;
  const blob = new Blob([JSON.stringify(state.lastEvalPayload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "rag_evaluation_report.json";
  a.click();
  URL.revokeObjectURL(url);
});

$("refreshHealthJsonBtn").addEventListener("click", () => loadHealth(false));

async function loadMcpManifest() {
  const box = $("mcpJsonBox");
  if (!box) return;
  try {
    const rpc = await apiJson("/mcp", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
    });
    box.textContent = JSON.stringify(rpc.result || rpc, null, 2);
  } catch (err) {
    box.textContent = `MCP error: ${err.message}`;
  }
}

if ($("pingMcpBtn")) {
  $("pingMcpBtn").addEventListener("click", loadMcpManifest);
}

/* Boot */
(async function init() {
  await loadHealth(true);
  await Promise.all([loadDocuments(), loadDataset(), loadMcpManifest()]);
})();
