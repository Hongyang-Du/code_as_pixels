/* Code as Pixels — SuperMimic-style Interactive Trajectory Tree Studio */

const state = {
  live: false,
  busy: false,
  config: {},
  cases: [],
  activeCase: null,
  staticGallery: null,
  tree: null,
  selectedBranch: null,
  forkTarget: null, // { branchId, step, preview, sigma, hasLatent }
  activeDraft: null,
  visualMode: "final_compare", // final_compare | draft_compare | mask | heatmap
  panelTab: "story", // story | human | ai
  curtainPct: 50,
};

const $ = (id) => document.getElementById(id);

function mediaUrl(rel) {
  if (!rel) return "";
  if (rel.startsWith("data:") || rel.startsWith("http") || rel.startsWith("/")) return rel;
  if (state.activeCase) return `/media-case/${encodeURIComponent(state.activeCase)}/${rel}`;
  return `/media/${rel}`;
}

function phaseLabel(step, T) {
  const frac = step / Math.max(1, T);
  if (step >= T) return "Final Render";
  if (frac <= 0.35) return "Layout & Count";
  if (frac <= 0.65) return "Structure & Form";
  return "Color & Detail";
}

function orderedBranches(tree) {
  const bs = Object.values(tree.branches || {});
  const byParent = {};
  for (const b of bs) {
    const p = b.parent_branch || "__root__";
    (byParent[p] = byParent[p] || []).push(b);
  }
  const out = [];
  function dfs(pid) {
    for (const b of byParent[pid] || []) {
      out.push(b);
      dfs(b.id);
    }
  }
  dfs("__root__");
  for (const b of bs) {
    if (!out.includes(b)) out.push(b);
  }
  return out;
}

function collectColumns(tree, branches) {
  const T = tree.steps || 50;
  const s = new Set();
  for (const b of branches) {
    for (const f of b.frames || []) s.add(Number(f.step));
    if (b.edit_step != null) s.add(Number(b.edit_step));
    if (b.reentry_step != null && b.reentry_step > 0) s.add(Number(b.reentry_step));
  }
  s.add(T);
  return Array.from(s).sort((a, b) => a - b);
}

/* ---------- Rendering: Header & Mode ---------- */

function renderHeader() {
  const badge = $("modeBadge");
  if (state.live) {
    badge.textContent = `Live GPU · ${(state.config.backbone || "flux").toUpperCase()}`;
    badge.classList.add("live");
  } else {
    badge.textContent = "Offline Explorer";
    badge.classList.remove("live");
  }

  $("liveComposer").hidden = !state.live;
  $("offlinePromptBar").hidden = state.live;
  $("offlineHumanNotice").hidden = state.live;
  const isStatic = Boolean(window.__CAP_STATIC_TREE__ || window.__CAP_STATIC_GALLERY__);
  $("exportBtn").hidden = isStatic;
  $("demoBtn").hidden = isStatic || state.cases.length > 0;

  renderGalleryBar();

  const tree = state.tree;
  if (!tree || !tree.prompt) {
    $("offlinePromptText").textContent = "No trajectory loaded yet. Click 'Load Demo' to explore an interactive example.";
    $("metaChips").innerHTML = "";
    return;
  }

  $("offlinePromptText").textContent = `“${tree.prompt}”`;
  if (state.live && !$("promptInput").value) {
    $("promptInput").value = tree.prompt;
  }
  const nBranches = Object.keys(tree.branches || {}).length;
  const chips = [
    (tree.backbone || "flux").toUpperCase(),
    `${tree.steps || 50} steps`,
    `Seed ${tree.seed ?? 42}`,
    `${nBranches} branch${nBranches === 1 ? "" : "es"}`,
  ];
  $("metaChips").innerHTML = chips.map((c) => `<span class="meta-chip">${c}</span>`).join("");

  const disabled = !state.live || state.busy;
  $("genBaseBtn").disabled = disabled;
  $("heroAiBtn").disabled = disabled || !tree.root_branch;
  $("runAiTakeoverBtn").disabled = disabled || !state.selectedBranch;
  $("previewDraftBtn").disabled = disabled || !state.forkTarget || !state.forkTarget.hasLatent;
  $("forkDenoiseBtn").disabled = disabled || !state.forkTarget || !state.forkTarget.hasLatent;
}

function renderGalleryBar() {
  const bar = $("galleryBar");
  const strip = $("galleryStrip");
  if (!state.cases || state.cases.length < 2) {
    bar.hidden = true;
    return;
  }
  bar.hidden = false;
  strip.innerHTML = state.cases
    .map((c) => {
      const act = c.id === state.activeCase ? "active" : "";
      return `
        <button class="gallery-card ${act}" type="button" data-case-id="${escapeHtml(c.id)}">
          <img class="gallery-thumb" src="${c.thumb}" alt="${escapeHtml(c.prompt)}">
          <div>
            <div class="gallery-title">${escapeHtml(c.prompt)}</div>
            <div class="gallery-meta">${escapeHtml((c.backbone || "flux").toUpperCase())} · ${c.n_branches} branches</div>
          </div>
        </button>`;
    })
    .join("");
  strip.querySelectorAll("[data-case-id]").forEach((btn) => {
    btn.addEventListener("click", () => switchCase(btn.dataset.caseId));
  });
}

async function switchCase(caseId) {
  if (!caseId || caseId === state.activeCase || state.busy) return;
  state.selectedBranch = null;
  state.forkTarget = null;
  state.activeDraft = null;
  $("draftPreviewBox").hidden = true;
  if (state.staticGallery && state.staticGallery[caseId]) {
    state.activeCase = caseId;
    applyPayload({
      live: false,
      busy: false,
      config: {},
      active_case: caseId,
      cases: state.cases,
      tree: state.staticGallery[caseId],
    });
    return;
  }
  try {
    const data = await apiPost("/api/switch-case", { case_id: caseId });
    applyPayload(data);
  } catch (e) {
    showError(e.message);
  }
}

/* ---------- Rendering: Interactive Trajectory Tree + SVG Connectors ---------- */

function renderTree() {
  const content = $("treeContent");
  const svg = $("treeSvg");
  const tree = state.tree;
  if (!tree || !Object.keys(tree.branches || {}).length) {
    content.innerHTML = `<div class="empty-note" style="margin:24px 0">No trajectory yet. Enter a prompt above and click <strong>Generate Base</strong>, or click <strong>Load Demo</strong>.</div>`;
    svg.innerHTML = "";
    return;
  }

  const branches = orderedBranches(tree);
  const cols = collectColumns(tree, branches);
  const T = tree.steps || 50;
  const gridCols = `210px repeat(${cols.length}, minmax(108px, 1fr))`;

  let html = `<div class="ruler" style="grid-template-columns:${gridCols}">`;
  html += `<div class="ruler-label">Branch</div>`;
  for (const k of cols) {
    const sig = tree.sigmas && tree.sigmas[k] != null ? `σ=${Number(tree.sigmas[k]).toFixed(2)}` : "";
    html += `<div class="ruler-tick"><div class="ruler-step">${k >= T ? "Final" : `Step ${k}`}</div><div class="ruler-phase">${k >= T ? `t=${T}` : sig || phaseLabel(k, T)}</div></div>`;
  }
  html += `</div>`;

  for (const b of branches) {
    const isSel = b.id === state.selectedBranch;
    const parent = b.parent_branch ? tree.branches[b.parent_branch] : null;
    const isHumanOnAi = b.author === "human" && parent && parent.author === "ai";
    const isAiOnHuman = b.author === "ai" && parent && parent.author === "human";
    const badgeCls = isHumanOnAi || isAiOnHuman
      ? "badge-collab"
      : b.author === "ai"
      ? "badge-ai"
      : b.author === "human"
      ? "badge-human"
      : "badge-base";
    const authorLbl = isHumanOnAi
      ? "Human × AI"
      : isAiOnHuman
      ? "AI × Human"
      : b.author === "ai"
      ? "AI"
      : b.author === "human"
      ? "Human"
      : "Base";
    const star = b.winner || b.ai_accepted ? `<span class="branch-badge badge-star">★ Selected</span>` : "";
    const stepMeta =
      b.parent_branch != null
        ? `from ${parent ? parent.label : b.parent_branch} · t${b.edit_step} → t${b.reentry_step}`
        : `t0 → t${T} · ${b.nfe || T} NFE`;

    html += `<div class="branch-row author-${b.author} ${isSel ? "selected" : ""}" data-branch="${b.id}" style="grid-template-columns:${gridCols}">`;
    html += `
      <div class="branch-meta" data-select-branch="${b.id}">
        <div class="branch-badge-row">
          <span class="branch-badge ${badgeCls}">${authorLbl} · ${b.label}</span>
          ${star}
        </div>
        <div class="branch-summary">${escapeHtml(b.short_summary || b.label)}</div>
        <div class="branch-sub">${escapeHtml(stepMeta)}</div>
      </div>`;

    const frameByStep = {};
    for (const f of b.frames || []) frameByStep[Number(f.step)] = f;
    const renderedSteps = (b.frames || []).filter((f) => f.preview).map((f) => Number(f.step)).sort((a, c) => a - c);
    const hasDraftEntry =
      b.parent_branch != null && !frameByStep[Number(b.reentry_step)] && Boolean(b.draft_view || b.draft);
    const calloutStep =
      b.parent_branch != null
        ? hasDraftEntry
          ? Number(b.reentry_step)
          : renderedSteps.length
          ? renderedSteps[0]
          : T
        : null;

    for (const k of cols) {
      const f = frameByStep[k];
      html += `<div class="node-cell" data-node="${b.id}:${k}">`;
      if (f && f.preview) {
        const isFinal = k >= T;
        const isTarget = state.forkTarget && state.forkTarget.branchId === b.id && state.forkTarget.step === k;
        const cls = [
          "step-card",
          isFinal ? "is-final" : "",
          isFinal && isSel ? `selected-final author-${b.author}` : "",
          isTarget ? "is-fork-target" : "",
        ].join(" ");
        const hoverText = isFinal ? "Inspect" : state.live && f.has_latent ? "+ Steer here" : "Inspect step";
        html += `
          <div class="${cls}" data-click-node="${b.id}" data-step="${k}">
            <img src="${mediaUrl(f.preview)}" alt="${b.label} step ${k}" loading="lazy">
            <button class="step-zoom-btn" type="button" title="Zoom full size" data-zoom-branch="${b.id}" data-zoom-step="${k}">⤢</button>
            <span class="step-hover-pill">${hoverText}</span>
          </div>`;
        if (calloutStep !== null && k === calloutStep) {
          const pillCls = isHumanOnAi || isAiOnHuman ? "code-pill-collab" : b.author === "human" ? "code-pill-human" : "code-pill-ai";
          const verb = b.reentry_step < b.edit_step ? `Rewind t${b.edit_step}→t${b.reentry_step}` : `Fork @ t${b.edit_step}`;
          const reviseText = (b.short_summary || b.instruction || b.label).trim();
          html += `
            <div class="fork-callout ${pillCls}" data-select-branch="${b.id}" title="${escapeHtml(b.instruction || b.diagnosis || reviseText)}">
              <span class="fork-callout-meta">&lt;/&gt; ${authorLbl} · ${verb}</span>
              <span class="fork-callout-text">${escapeHtml(reviseText)}</span>
            </div>`;
        }
      } else if (b.parent_branch != null && k === Number(b.reentry_step) && !frameByStep[k] && b.draft_view) {
        // Show the code draft thumbnail right at the re-entry step when the branch has no separate preview at reentry_step!
        const pillCls = isHumanOnAi || isAiOnHuman ? "code-pill-collab" : b.author === "human" ? "code-pill-human" : "code-pill-ai";
        const verb = b.reentry_step < b.edit_step ? `Rewind t${b.edit_step}→t${b.reentry_step}` : `Code @ t${b.edit_step}`;
        const reviseText = (b.short_summary || b.instruction || b.label).trim();
        html += `
          <div class="step-card" data-select-branch="${b.id}" data-draft-zoom="${b.id}">
            <img src="${mediaUrl(b.draft_view || b.draft)}" alt="${b.label} code draft" loading="lazy">
            <button class="step-zoom-btn" type="button" title="Zoom code draft" data-zoom-draft="${b.id}">⤢</button>
            <span class="step-hover-pill">Code Draft</span>
          </div>
          <div class="fork-callout ${pillCls}" data-select-branch="${b.id}" title="${escapeHtml(b.instruction || b.diagnosis || reviseText)}">
            <span class="fork-callout-meta">&lt;/&gt; ${authorLbl} · ${verb}</span>
            <span class="fork-callout-text">${escapeHtml(reviseText)}</span>
          </div>`;
      }
      html += `</div>`;
    }
    html += `</div>`;
  }

  content.innerHTML = html;

  // Bind click events
  content.querySelectorAll("[data-select-branch]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      selectBranch(el.dataset.selectBranch);
    });
  });

  content.querySelectorAll("[data-click-node]").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      const bid = el.dataset.clickNode;
      const step = Number(el.dataset.step);
      selectBranch(bid);
      if (step < T) {
        selectForkTarget(bid, step);
        setPanelTab("human");
      } else {
        setPanelTab("story");
      }
    });
    el.addEventListener("dblclick", (e) => {
      e.stopPropagation();
      openBranchLightbox(el.dataset.clickNode, Number(el.dataset.step));
    });
  });

  content.querySelectorAll("[data-zoom-branch]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      openBranchLightbox(btn.dataset.zoomBranch, Number(btn.dataset.zoomStep));
    });
  });

  content.querySelectorAll("[data-zoom-draft]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      openBranchLightbox(btn.dataset.zoomDraft, "draft");
    });
  });

  content.querySelectorAll("[data-draft-zoom]").forEach((el) => {
    el.addEventListener("dblclick", (e) => {
      e.stopPropagation();
      openBranchLightbox(el.dataset.draftZoom, "draft");
    });
  });

  requestAnimationFrame(() => drawConnectors(branches));
}

function drawConnectors(branches) {
  const svg = $("treeSvg");
  const stage = $("treeStage");
  if (!stage) return;
  const sRect = stage.getBoundingClientRect();
  svg.setAttribute("viewBox", `0 0 ${sRect.width} ${sRect.height}`);
  svg.setAttribute("width", sRect.width);
  svg.setAttribute("height", sRect.height);

  const paths = [];
  const centerOf = (bid, step) => {
    const el = stage.querySelector(`[data-node="${bid}:${step}"] .step-card`) || stage.querySelector(`[data-node="${bid}:${step}"]`);
    if (!el) return null;
    const r = el.getBoundingClientRect();
    return { x: r.left - sRect.left + r.width / 2, y: r.top - sRect.top + r.height / 2, r };
  };

  for (const b of branches) {
    const isSel = b.id === state.selectedBranch;
    const stroke = b.author === "ai" ? "#0071e3" : b.author === "human" ? "#0f766e" : "#8e8e93";
    const railW = isSel ? 2.8 : 2.2;
    const forkW = isSel ? 3.2 : 2.5;
    const frameSteps = (b.frames || []).filter((f) => f.preview).map((f) => Number(f.step));
    const hasDraftEntry =
      b.parent_branch != null && !frameSteps.includes(Number(b.reentry_step)) && Boolean(b.draft_view || b.draft);
    const allSteps = Array.from(new Set(hasDraftEntry ? [Number(b.reentry_step), ...frameSteps] : frameSteps)).sort(
      (a, c) => a - c
    );

    // Horizontal rail connecting every rendered node on this branch
    for (let i = 0; i + 1 < allSteps.length; i++) {
      const p1 = centerOf(b.id, allSteps[i]);
      const p2 = centerOf(b.id, allSteps[i + 1]);
      if (p1 && p2) {
        paths.push(
          `<line x1="${p1.x + p1.r.width / 2}" y1="${p1.y}" x2="${p2.x - p2.r.width / 2}" y2="${p2.y}" stroke="${stroke}" stroke-width="${railW}" stroke-opacity="${isSel ? 0.85 : 0.45}" stroke-linecap="round" />`
        );
      }
    }

    // Bezier fork curve from parent(edit_step) bottom edge -> child entry node top edge
    if (b.parent_branch && allSteps.length) {
      const src = centerOf(b.parent_branch, b.edit_step);
      const dst = centerOf(b.id, allSteps[0]);
      if (src && dst) {
        const y1 = src.y + src.r.height / 2 + 2;
        const y2 = dst.y - dst.r.height / 2 - 2;
        const midY = y1 + (y2 - y1) * 0.55;
        const isRewind = Number(b.reentry_step) < Number(b.edit_step);
        const d = `M ${src.x} ${y1} C ${src.x} ${midY}, ${dst.x} ${midY}, ${dst.x} ${y2}`;
        paths.push(
          `<path d="${d}" fill="none" stroke="${stroke}" stroke-width="${forkW}" stroke-opacity="${isSel ? 0.95 : 0.65}" ${isRewind ? 'stroke-dasharray="6 4"' : ""} stroke-linecap="round" />`
        );
        paths.push(`<circle cx="${src.x}" cy="${y1}" r="4" fill="${stroke}" />`);
        paths.push(`<circle cx="${dst.x}" cy="${y2}" r="4.5" fill="${stroke}" />`);
      }
    }
  }
  svg.innerHTML = paths.join("");
}

/* ---------- Rendering: Visual Inspector & Curtain Slider ---------- */

function renderInspector() {
  const tree = state.tree;
  if (!tree || !state.selectedBranch || !tree.branches[state.selectedBranch]) return;
  const b = tree.branches[state.selectedBranch];
  const parent = b.parent_branch ? tree.branches[b.parent_branch] : null;

  $("inspBranchTag").textContent = b.author === "ai" ? "AI Takeover Branch" : b.author === "human" ? "Human Co-Pilot Branch" : "Baseline Trajectory";
  $("inspTitle").textContent = `${b.label} — ${b.short_summary || ""}`;
  $("aiBranchHint").textContent = `Target branch: ${b.label} (${b.id})`;

  // Segmented tabs availability
  const hasParent = Boolean(parent);
  $("viewModeSeg").querySelectorAll(".seg-btn").forEach((btn) => {
    const m = btn.dataset.view;
    btn.classList.toggle("active", m === state.visualMode);
    if (!hasParent && m !== "final_compare") {
      btn.disabled = true;
      btn.style.opacity = "0.4";
    } else {
      btn.disabled = false;
      btn.style.opacity = "1";
    }
  });

  const curtain = $("curtainBox");
  const single = $("singleImgWrap");

  if (!hasParent) {
    curtain.hidden = true;
    single.hidden = false;
    $("singleImg").src = mediaUrl(b.final_image);
    $("singleImgTag").textContent = "Base Final (Plain ODE)";
    $("visualCaption").textContent = "Untouched baseline generation from frozen flow matching. Click any child branch to compare before & after code guidance.";
  } else if (state.visualMode === "final_compare") {
    curtain.hidden = false;
    single.hidden = true;
    $("curtainBefore").src = mediaUrl(parent.final_image);
    $("curtainAfter").src = mediaUrl(b.final_image);
    $("tagLeft").textContent = `${parent.label} Final`;
    $("tagRight").textContent = `${b.label} Final`;
    $("visualCaption").textContent = "Drag horizontally to see how the mid-trajectory pixel edit reshaped the final denoised image while preserving untouched regions.";
  } else if (state.visualMode === "draft_compare") {
    const parentFrame = (parent.frames || []).find((f) => Number(f.step) === Number(b.edit_step));
    curtain.hidden = false;
    single.hidden = true;
    $("curtainBefore").src = mediaUrl(parentFrame ? parentFrame.preview : parent.final_image);
    $("curtainAfter").src = mediaUrl(b.draft_view || b.draft);
    $("tagLeft").textContent = `Step ${b.edit_step} Preview`;
    $("tagRight").textContent = "After edit_image(img)";
    $("visualCaption").textContent = `What the Python code literally drew onto the noisy step-${b.edit_step} preview before latent re-entry at step ${b.reentry_step}.`;
  } else if (state.visualMode === "mask") {
    curtain.hidden = true;
    single.hidden = false;
    $("singleImg").src = mediaUrl(b.mask_overlay || b.mask);
    $("singleImgTag").textContent = "Edited Region Mask";
    $("visualCaption").textContent = "Green contour marks the latent region updated during masked re-entry; pixels outside remain anchored to the parent trajectory.";
  } else {
    curtain.hidden = true;
    single.hidden = false;
    $("singleImg").src = mediaUrl(b.diff_vs_parent || b.final_image);
    $("singleImgTag").textContent = "Pixel Difference Heatmap";
    $("visualCaption").textContent = "Bright regions show where the child final diverged from its parent; dark regions stayed faithful.";
  }

  // Telemetry chips
  const chips = [];
  if (b.parent_branch) {
    chips.push(`Edit t=${b.edit_step} → Re-entry t=${b.reentry_step}`);
    if (b.controls) {
      chips.push(`Noise: ${b.controls.eps_mode}`);
      if (b.controls.sde_steps > 0) chips.push(`SDE ${b.controls.sde_steps}×η${b.controls.eta}`);
      if (b.controls.mask_frac != null) chips.push(`Mask ${(b.controls.mask_frac * 100).toFixed(1)}%`);
    }
  }
  if (b.nfe != null) chips.push(`${b.nfe} NFE`);
  if (b.seconds != null) chips.push(`${b.seconds}s`);
  $("statStrip").innerHTML = chips.map((c) => `<span class="stat-chip">${c}</span>`).join("");

  // Story & Code tab
  if (b.instruction) {
    $("humanPromptBox").hidden = false;
    $("humanPromptVal").textContent = b.instruction;
  } else {
    $("humanPromptBox").hidden = true;
  }

  $("diagnosisVal").textContent = b.diagnosis || "Baseline trajectory without code edits.";
  if (b.code_plan) {
    $("planBlock").hidden = false;
    $("planVal").textContent = b.code_plan;
  } else {
    $("planBlock").hidden = true;
  }

  if (b.code && b.code.trim()) {
    $("codeBlock").hidden = false;
    $("codeVal").textContent = b.code;
    $("baseNote").hidden = true;
  } else {
    $("codeBlock").hidden = true;
    $("baseNote").hidden = false;
  }
}

function selectBranch(bid) {
  state.selectedBranch = bid;
  renderHeader();
  renderTree();
  renderInspector();
}

function selectForkTarget(branchId, step) {
  const b = state.tree.branches[branchId];
  const f = (b.frames || []).find((fr) => Number(fr.step) === Number(step));
  if (!f) return;
  state.forkTarget = { branchId, step, preview: f.preview, sigma: f.sigma, hasLatent: Boolean(f.has_latent) };
  state.activeDraft = null;
  $("draftPreviewBox").hidden = true;
  $("forkThumb").src = mediaUrl(f.preview);
  $("forkTargetTitle").textContent = `${b.label} · Step ${step}/${state.tree.steps}`;
  $("forkTargetSub").textContent = f.has_latent
    ? `σ = ${Number(f.sigma).toFixed(3)} · Cached latent ready for instant branching`
    : `σ = ${Number(f.sigma).toFixed(3)} · Preview only (offline replay)`;
  renderHeader();
  renderTree();
}

function setPanelTab(tab) {
  state.panelTab = tab;
  $("panelTabSeg").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  $("tabStory").hidden = tab !== "story";
  $("tabHuman").hidden = tab !== "human";
  $("tabAi").hidden = tab !== "ai";
}

/* ---------- Curtain Slider Interaction ---------- */

function setCurtain(pct) {
  state.curtainPct = Math.max(0, Math.min(100, pct));
  $("curtainBeforeWrap").style.clipPath = `inset(0 ${100 - state.curtainPct}% 0 0)`;
  $("curtainHandle").style.left = `${state.curtainPct}%`;
}

function initCurtain() {
  const box = $("curtainBox");
  let dragging = false;
  const move = (clientX) => {
    const r = box.getBoundingClientRect();
    setCurtain(((clientX - r.left) / Math.max(1, r.width)) * 100);
  };
  box.addEventListener("pointerdown", (e) => {
    dragging = true;
    box.setPointerCapture(e.pointerId);
    move(e.clientX);
  });
  box.addEventListener("pointermove", (e) => {
    if (dragging) move(e.clientX);
  });
  box.addEventListener("pointerup", () => { dragging = false; });
}

/* ---------- Full-Resolution Lightbox Viewer ---------- */

const lbState = { items: [], idx: 0 };

function renderLightboxItem() {
  if (!lbState.items.length) return;
  const it = lbState.items[lbState.idx];
  $("lbImg").src = mediaUrl(it.src);
  $("lbTitle").textContent = it.title;
  $("lbSub").textContent = `${it.sub || ""}  (${lbState.idx + 1}/${lbState.items.length})`;
  $("lbPrev").disabled = lbState.items.length <= 1;
  $("lbNext").disabled = lbState.items.length <= 1;
}

function openLightbox(items, startIdx = 0) {
  if (!items || !items.length) return;
  lbState.items = items;
  lbState.idx = Math.max(0, Math.min(items.length - 1, startIdx));
  renderLightboxItem();
  $("lightbox").hidden = false;
}

function closeLightbox() {
  $("lightbox").hidden = true;
}

function openBranchLightbox(branchId, targetStepOrKind) {
  const tree = state.tree;
  if (!tree || !tree.branches[branchId]) return;
  const b = tree.branches[branchId];
  const T = tree.steps || 50;
  const items = [];
  let startIdx = 0;

  if (b.parent_branch && (b.draft || b.draft_view)) {
    if (targetStepOrKind === "draft") startIdx = items.length;
    items.push({
      src: b.draft || b.draft_view,
      title: `${b.label} · Code Draft`,
      sub: `edit_image(img) @ step ${b.edit_step} → re-entry ${b.reentry_step}`,
    });
  }
  if (b.parent_branch && (b.mask_overlay || b.mask)) {
    if (targetStepOrKind === "mask") startIdx = items.length;
    items.push({
      src: b.mask_overlay || b.mask,
      title: `${b.label} · Edit Mask`,
      sub: `Masked region contour`,
    });
  }
  for (const f of (b.frames || []).filter((fr) => fr.preview || fr.full_preview)) {
    if (Number(f.step) === Number(targetStepOrKind)) startIdx = items.length;
    items.push({
      src: f.full_preview || f.preview,
      title: `${b.label} · ${Number(f.step) >= T ? "Final Image" : `Step ${f.step}/${T}`}`,
      sub: Number(f.step) >= T ? (b.short_summary || "Final render") : `σ = ${Number(f.sigma).toFixed(4)}`,
    });
  }
  if (b.diff_vs_parent) {
    if (targetStepOrKind === "heatmap") startIdx = items.length;
    items.push({
      src: b.diff_vs_parent,
      title: `${b.label} · Pixel Difference Heatmap`,
      sub: `Change vs parent branch`,
    });
  }
  openLightbox(items, startIdx);
}

/* ---------- Backend API & SSE ---------- */

function showError(msg) {
  const b = $("errorBanner");
  if (!msg) { b.hidden = true; return; }
  b.textContent = msg;
  b.hidden = false;
}

function setProgress(active, text = "", step = 0, total = 0) {
  $("progressBarWrap").hidden = !active;
  if (!active) return;
  $("progressText").textContent = text;
  if (total > 0) {
    const pct = Math.min(100, Math.round((step / total) * 100));
    $("progressPct").textContent = `${pct}%`;
    $("progressFill").style.width = `${pct}%`;
  } else {
    $("progressPct").textContent = "";
    $("progressFill").style.width = "35%";
  }
}

async function apiPost(url, payload = {}) {
  showError("");
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function applyPayload(payload) {
  state.live = Boolean(payload.live);
  state.busy = Boolean(payload.busy);
  state.config = payload.config || {};
  if (Array.isArray(payload.cases)) state.cases = payload.cases;
  if (payload.active_case !== undefined) state.activeCase = payload.active_case;
  state.tree = payload.tree;
  if (state.live && state.tree && state.tree.prompt) {
    $("promptInput").value = state.tree.prompt;
  }
  if (state.tree && state.tree.branches) {
    const sel = state.tree.selected_branch;
    if (!state.selectedBranch || !state.tree.branches[state.selectedBranch]) {
      state.selectedBranch = sel && state.tree.branches[sel] ? sel : state.tree.root_branch;
    }
    if (!state.forkTarget && state.selectedBranch) {
      const b = state.tree.branches[state.selectedBranch];
      const mid = (b.frames || []).find((f) => f.step < state.tree.steps && f.step >= 20) || (b.frames || [])[0];
      if (mid && mid.step < state.tree.steps) {
        selectForkTarget(b.id, mid.step);
      }
    }
  }
  renderHeader();
  renderTree();
  renderInspector();
}

async function refreshState() {
  const res = await fetch("/api/state");
  applyPayload(await res.json());
}

function connectEvents() {
  const es = new EventSource("/api/events");
  es.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.event === "job_start" || msg.event === "status" || msg.event === "progress") {
        state.busy = true;
        setProgress(true, msg.message || "Working...", msg.step || 0, msg.total || 0);
        renderHeader();
      } else if (msg.event === "branch_done") {
        if (msg.branch) {
          state.selectedBranch = msg.branch.id;
        }
        refreshState();
      } else if (msg.event === "job_done" || msg.event === "ai_accept") {
        state.busy = false;
        setProgress(false);
        refreshState();
      } else if (msg.event === "job_error") {
        state.busy = false;
        setProgress(false);
        showError(msg.message || "Generation failed.");
        renderHeader();
      } else if (msg.event === "tree_updated") {
        refreshState();
      }
    } catch (_) {}
  };
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

/* ---------- Boot & Event Wiring ---------- */

function bindUI() {
  initCurtain();
  setCurtain(50);

  $("lbClose").addEventListener("click", closeLightbox);
  $("lbBody").addEventListener("click", (e) => { if (e.target === $("lbBody")) closeLightbox(); });
  $("lbPrev").addEventListener("click", () => {
    if (!lbState.items.length) return;
    lbState.idx = (lbState.idx - 1 + lbState.items.length) % lbState.items.length;
    renderLightboxItem();
  });
  $("lbNext").addEventListener("click", () => {
    if (!lbState.items.length) return;
    lbState.idx = (lbState.idx + 1) % lbState.items.length;
    renderLightboxItem();
  });
  document.addEventListener("keydown", (e) => {
    if ($("lightbox").hidden) return;
    if (e.key === "Escape") closeLightbox();
    else if (e.key === "ArrowLeft") $("lbPrev").click();
    else if (e.key === "ArrowRight") $("lbNext").click();
  });

  $("expandStageBtn").addEventListener("click", () => {
    if (!state.selectedBranch) return;
    const T = (state.tree && state.tree.steps) || 50;
    const map = { final_compare: T, draft_compare: "draft", mask: "mask", heatmap: "heatmap" };
    openBranchLightbox(state.selectedBranch, map[state.visualMode] ?? T);
  });
  $("singleImg").addEventListener("click", () => $("expandStageBtn").click());
  $("draftPreviewImg").addEventListener("click", () => {
    if (state.activeDraft) {
      openLightbox([{ src: state.activeDraft.overlay_image || state.activeDraft.draft_image, title: "Human Code Draft Preview", sub: state.activeDraft.summary || "" }], 0);
    }
  });

  $("viewModeSeg").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn || btn.disabled) return;
    state.visualMode = btn.dataset.view;
    renderInspector();
  });

  $("panelTabSeg").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    setPanelTab(btn.dataset.tab);
  });

  $("copyCodeBtn").addEventListener("click", async () => {
    await navigator.clipboard.writeText($("codeVal").textContent || "");
    $("copyCodeBtn").textContent = "Copied";
    setTimeout(() => { $("copyCodeBtn").textContent = "Copy"; }, 1200);
  });

  $("suggestionChips").addEventListener("click", (e) => {
    const chip = e.target.closest(".chip");
    if (chip) $("humanInstrInput").value = chip.dataset.text;
  });

  $("demoBtn").addEventListener("click", async () => {
    try {
      state.selectedBranch = null;
      state.forkTarget = null;
      const data = await apiPost("/api/demo");
      applyPayload(data);
    } catch (e) { showError(e.message); }
  });

  $("genBaseBtn").addEventListener("click", async () => {
    try {
      state.selectedBranch = null;
      state.forkTarget = null;
      await apiPost("/api/generate-base", {
        prompt: $("promptInput").value.trim(),
        seed: Number($("seedInput").value || 42),
      });
    } catch (e) { showError(e.message); }
  });

  const triggerAi = async () => {
    try {
      const strat = document.querySelector('input[name="aiStrategy"]:checked')?.value || "filmstrip";
      await apiPost("/api/ai-takeover", { branch_id: state.selectedBranch, strategy: strat, rounds: 2 });
    } catch (e) { showError(e.message); }
  };
  $("heroAiBtn").addEventListener("click", triggerAi);
  $("runAiTakeoverBtn").addEventListener("click", triggerAi);

  $("previewDraftBtn").addEventListener("click", async () => {
    if (!state.forkTarget) return;
    try {
      setProgress(true, "Agent writing pixel code draft...", 0, 0);
      const res = await apiPost("/api/human-draft", {
        parent_branch: state.forkTarget.branchId,
        edit_step: state.forkTarget.step,
        instruction: $("humanInstrInput").value.trim(),
      });
      setProgress(false);
      state.activeDraft = res.draft;
      $("draftPreviewBox").hidden = false;
      $("draftPreviewImg").src = mediaUrl(res.draft.overlay_image || res.draft.draft_image);
      $("draftSummary").textContent = res.draft.summary || res.draft.instruction;
      $("draftMeta").textContent = `Re-entry t=${res.draft.reentry_step} · ${res.draft.controls.eps_mode} · Mask ${(res.draft.controls.mask_frac * 100).toFixed(1)}%`;
      $("draftCodeEditor").value = res.draft.code;
      $("advReentry").value = res.draft.reentry_step;
    } catch (e) {
      setProgress(false);
      showError(e.message);
    }
  });

  $("rerunCodeBtn").addEventListener("click", async () => {
    if (!state.activeDraft) return;
    try {
      const res = await apiPost("/api/human-rerun-code", {
        draft_id: state.activeDraft.id,
        code: $("draftCodeEditor").value,
      });
      state.activeDraft = res.draft;
      $("draftPreviewImg").src = `${mediaUrl(res.draft.overlay_image || res.draft.draft_image)}?t=${Date.now()}`;
      $("draftMeta").textContent = `Updated · Mask ${(res.draft.controls.mask_frac * 100).toFixed(1)}%`;
    } catch (e) { showError(e.message); }
  });

  $("forkDenoiseBtn").addEventListener("click", async () => {
    if (!state.forkTarget) return;
    try {
      const reVal = Number($("advReentry").value || 0);
      const sdeRaw = $("advSdeSteps").value;
      const etaRaw = $("advEta").value;
      await apiPost("/api/human-fork", {
        parent_branch: state.forkTarget.branchId,
        edit_step: state.forkTarget.step,
        instruction: $("humanInstrInput").value.trim(),
        draft_id: state.activeDraft ? state.activeDraft.id : null,
        code: state.activeDraft ? $("draftCodeEditor").value : null,
        reentry_step: reVal > 0 ? reVal : null,
        eps_mode: $("advEps").value || null,
        sde_steps: sdeRaw !== "" ? Number(sdeRaw) : null,
        eta: etaRaw !== "" ? Number(etaRaw) : null,
      });
    } catch (e) { showError(e.message); }
  });

  window.addEventListener("resize", () => {
    if (state.tree) drawConnectors(orderedBranches(state.tree));
  });
}

document.addEventListener("DOMContentLoaded", () => {
  bindUI();
  if (window.__CAP_STATIC_GALLERY__) {
    state.staticGallery = window.__CAP_STATIC_GALLERY__;
    const ids = Object.keys(state.staticGallery);
    const cases = ids.map((id) => {
      const tr = state.staticGallery[id];
      const bs = tr.branches || {};
      const sel = bs[tr.selected_branch] || bs[tr.root_branch];
      return {
        id,
        prompt: tr.prompt || id,
        backbone: tr.backbone || "flux",
        n_branches: Object.keys(bs).length,
        thumb: sel ? sel.final_image || "" : "",
      };
    });
    const first = ids[0];
    applyPayload({ live: false, busy: false, config: {}, active_case: first, cases, tree: state.staticGallery[first] });
  } else if (window.__CAP_STATIC_TREE__) {
    applyPayload({ live: false, busy: false, config: {}, tree: window.__CAP_STATIC_TREE__ });
  } else {
    refreshState();
    connectEvents();
  }
});
