/* ==========================================================================
   GPT-6.2 Astra · 2D Grounding → 3D Reasoning Trajectory Interactive Showcase
   Augen Frosted Two-Tone Academic Studio (DiffusionPOND Aesthetic)
   ========================================================================== */

(() => {
  const STATE = {
    site: null,
    filterStage: "all",
    searchQuery: "",
    caseCache: {},
    trajCache: {},
    pointsCache: {},
    labCache: {},
    svgCache: {},
    codeCache: {},
    activeCleanup: null,
    seekVideoFn: null,
    jumpInspectorFn: null,
    pendingDocTab: null,
    pendingCoTIdx: null,
    gtFilter: "all",
    lightbox: { items: [], index: 0, zoom: 1, panX: 0, panY: 0 },
  };
  const isTouchDevice = () => window.matchMedia && window.matchMedia("(pointer: coarse)").matches;

  const LIGHT_SERIES = ["#0071e3", "#d97706", "#6d28d9", "#c9302c", "#157347", "#0284c7", "#be185d"];
  const DARK_SERIES = ["#6eb8ff", "#fbbf24", "#a78bfa", "#fb7185", "#34d399", "#38bdf8", "#f472b6"];

  const COT_LIGHT_COLORS = ["#0071e3", "#d97706", "#c2410c", "#0284c7", "#157347", "#6d28d9"];
  const COT_DARK_COLORS = ["#6eb8ff", "#fbbf24", "#fb923c", "#38bdf8", "#34d399", "#a78bfa"];

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const I18N = window.ASTRA_I18N || {
    getLang: () => "zh", isEn: () => false, setLang: () => {},
    t: (k) => k, stageLabel: (_id, z) => z, flagship: (_id, z) => z,
    caseField: (_c, _f, z) => z, cotLabel: (z) => z,
  };
  const t = (k, v) => I18N.t(k, v);
  const cTitle = (c) => I18N.caseField(c, "short_title", c.short_title);
  const cHook = (c) => I18N.caseField(c, "hook_question", c.hook_question);
  const cGtBadge = (c) => I18N.caseField(c, "gt_badge", c.gt_badge);
  const cGtHead = (c) => I18N.caseField(c, "gt_headline", (c.gt && c.gt.headline) || c.gt_headline || "");
  const cGtPair = (c) => I18N.caseField(c, "gt_pairing", (c.gt && c.gt.pairing_note) || "");
  const cMetricLbl = (c) => I18N.caseField(c, "metric_label", c.highlight_metric?.label || "");

  function isDark() {
    return document.documentElement.getAttribute("data-theme") === "dark";
  }

  function seriesColor(i) {
    const pal = isDark() ? DARK_SERIES : LIGHT_SERIES;
    return pal[i % pal.length];
  }

  function cotNodeColor(i) {
    const pal = isDark() ? COT_DARK_COLORS : COT_LIGHT_COLORS;
    return pal[i % pal.length];
  }

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderMathTex(tex, displayMode) {
    if (window.katex && typeof window.katex.renderToString === "function") {
      try {
        return window.katex.renderToString(tex.trim(), {
          displayMode,
          throwOnError: false,
          strict: false,
        });
      } catch (_) {}
    }
    return displayMode
      ? `<div class="math-block mono">${esc(tex.trim())}</div>`
      : `<code class="math-inline">${esc(tex.trim())}</code>`;
  }

  /* ==================== KaTeX-Aware Markdown Renderer ==================== */
  function renderMarkdown(md, opts = {}) {
    if (!md) return "";
    const addHeadingIds = !!opts.addHeadingIds;
    let headingCounter = 0;

    const mathBlocks = [];
    const normalized = md.replace(/\r\n/g, "\n").replace(/\\\[([\s\S]*?)\\\]/g, (_, tex) => {
      const id = mathBlocks.length;
      mathBlocks.push(tex);
      return `\n\n@@MATHBLOCK_${id}@@\n\n`;
    });

    const lines = normalized.split("\n");
    let html = "";
    let i = 0;

    function inlineFmt(s) {
      const inlines = [];
      const work = s.replace(/\\\((.+?)\\\)/g, (_, tex) => {
        const id = inlines.length;
        inlines.push(tex);
        return `@@MATHINLINE_${id}@@`;
      });

      let out = esc(work);
      out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
      out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      out = out.replace(/\[([^\]]+)\]\((?:&lt;)?([^)&]+?)(?:&gt;)?\)/g, (_, txt, url) => {
        if (url.startsWith("codex://") || url.endsWith(".md") || url.includes("index.html")) {
          return `<span class="mono" style="color:var(--ink-muted)">${txt}</span>`;
        }
        return `<a href="${url}" target="_blank" rel="noopener">${txt}</a>`;
      });
      out = out.replace(/@@MATHINLINE_(\d+)@@/g, (_, id) => {
        return `<span class="math-inline">${renderMathTex(inlines[Number(id)], false)}</span>`;
      });
      return out;
    }

    while (i < lines.length) {
      const line = lines[i];

      const mbm = line.trim().match(/^@@MATHBLOCK_(\d+)@@$/);
      if (mbm) {
        html += `<div class="math-block">${renderMathTex(mathBlocks[Number(mbm[1])], true)}</div>`;
        i++;
        continue;
      }

      if (/^(```|~~~)/.test(line.trim())) {
        const fence = line.trim().slice(0, 3);
        const code = [];
        i++;
        while (i < lines.length && !lines[i].trim().startsWith(fence)) {
          code.push(lines[i]);
          i++;
        }
        i++;
        html += `<pre><code>${esc(code.join("\n"))}</code></pre>`;
        continue;
      }

      if (!line.trim()) { i++; continue; }

      const hm = line.match(/^(#{1,4})\s+(.+)$/);
      if (hm) {
        const lvl = hm[1].length;
        const idAttr = addHeadingIds && lvl === 3 ? ` id="td-sec-${headingCounter++}"` : "";
        html += `<h${lvl}${idAttr}>${inlineFmt(hm[2])}</h${lvl}>`;
        i++;
        continue;
      }

      if (line.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|/.test(lines[i + 1])) {
        const parseRow = (r) =>
          r.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
        const headers = parseRow(line);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
          rows.push(parseRow(lines[i]));
          i++;
        }
        html += `<div class="table-scroll-wrap"><table><thead><tr>${headers
          .map((h) => `<th>${inlineFmt(h)}</th>`)
          .join("")}</tr></thead><tbody>${rows
          .map((r) => `<tr>${r.map((c) => `<td>${inlineFmt(c)}</td>`).join("")}</tr>`)
          .join("")}</tbody></table></div>`;
        continue;
      }

      if (/^\s*[-*]\s+/.test(line)) {
        html += "<ul>";
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          html += `<li>${inlineFmt(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`;
          i++;
        }
        html += "</ul>";
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        html += "<ol>";
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          html += `<li>${inlineFmt(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`;
          i++;
        }
        html += "</ol>";
        continue;
      }

      const para = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^(#{1,4}\s|```|~~~|\s*[-*]\s+|\s*\d+\.\s+|@@MATHBLOCK_)/.test(lines[i])
      ) {
        if (lines[i].includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|/.test(lines[i + 1])) break;
        para.push(lines[i].trim());
        i++;
      }
      html += `<p>${inlineFmt(para.join(" "))}</p>`;
    }
    return html;
  }

  /* ==================== Theme, Topbar & Dropdown ==================== */
  function initTheme() {
    const saved = localStorage.getItem("astra_theme");
    if (saved === "dark" || saved === "light") {
      document.documentElement.setAttribute("data-theme", saved);
    }
    $("#theme-toggle").addEventListener("click", () => {
      const cur = isDark() ? "dark" : "light";
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("astra_theme", next);
      window.dispatchEvent(new CustomEvent("astra-theme-change"));
    });
  }

  function syncStaticChromeLang() {
    const navHome = $('[data-nav="home"]');
    if (navHome) navHome.textContent = t("nav_home");
    const navCases = $('[data-home-jump="sec-cases"]');
    if (navCases) navCases.textContent = t("nav_cases");
    const navGt = $('[data-home-jump="sec-gt"]');
    if (navGt) navGt.textContent = t("nav_gt");
    const lbReset = $("#lb-zoom-reset");
    if (lbReset) lbReset.textContent = t("lb_reset");
  }

  function populateCaseDropdown(currentId = null) {
    const dd = $("#case-dropdown");
    const cases = STATE.site.cases;
    dd.innerHTML = cases
      .map(
        (c) => `
      <a href="#/case/${c.id}" data-prefetch-case="${c.id}" class="${c.id === currentId ? "current" : ""}">
        <span class="dd-num">${c.id}</span>
        <span class="dd-title">${esc(cTitle(c))}</span>
      </a>`
      )
      .join("");
    const cur = cases.find((c) => c.id === currentId);
    $("#case-jump-label").textContent = cur ? `${cur.id} · ${cTitle(cur)}` : t("jump_case");
    $$("[data-prefetch-case]", dd).forEach((a) =>
      a.addEventListener("pointerenter", () => prefetchCase(a.dataset.prefetchCase), { passive: true })
    );
  }

  function initTopbarControls() {
    syncStaticChromeLang();
    const langBtn = $("#lang-toggle");
    if (langBtn) {
      langBtn.addEventListener("click", () => {
        I18N.setLang(I18N.isEn() ? "zh" : "en");
        syncStaticChromeLang();
        handleRoute();
      });
    }
    const btn = $("#case-jump-btn");
    const dd = $("#case-dropdown");
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = dd.hidden;
      dd.hidden = !willOpen;
      btn.setAttribute("aria-expanded", String(willOpen));
    });
    document.addEventListener("click", () => {
      dd.hidden = true;
      btn.setAttribute("aria-expanded", "false");
    });
    dd.addEventListener("click", () => {
      dd.hidden = true;
      btn.setAttribute("aria-expanded", "false");
    });
    $$("[data-home-jump]").forEach((a) => {
      a.addEventListener("click", () => {
        const targetId = a.dataset.homeJump;
        if (window.location.hash && window.location.hash !== "#/") {
          window.location.hash = "#/";
          setTimeout(() => {
            const el = document.getElementById(targetId);
            if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
          }, 80);
        } else {
          const el = document.getElementById(targetId);
          if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      });
    });
  }

  /* ==================== Lightbox & Modal (With Wheel Zoom, Double-Click & Drag-to-Pan) ==================== */
  function openLightbox(items, startIndex = 0) {
    STATE.lightbox.items = items;
    STATE.lightbox.index = Math.max(0, Math.min(startIndex, items.length - 1));
    STATE.lightbox.zoom = 1;
    STATE.lightbox.panX = 0;
    STATE.lightbox.panY = 0;
    renderLightbox();
    $("#lightbox").hidden = false;
    document.body.style.overflow = "hidden";
  }
  function closeLightbox() {
    $("#lightbox").hidden = true;
    document.body.style.overflow = "";
  }
  function renderLightbox() {
    const { items, index, zoom, panX, panY } = STATE.lightbox;
    const item = items[index];
    if (!item) return;
    $("#lb-counter").textContent = `${index + 1} / ${items.length}`;
    $("#lb-caption").textContent = item.caption || item.label || "";
    const img = $("#lb-img");
    if (img.getAttribute("src") !== item.src) img.src = item.src;
    img.style.transform = `translate3d(${panX}px, ${panY}px, 0) scale(${zoom})`;
    $("#lb-stage").classList.toggle("is-zoomed", zoom > 1.05);
    $("#lb-zoom-val").textContent = `${Math.round(zoom * 100)}%`;
    $("#lb-prev").style.display = items.length > 1 ? "grid" : "none";
    $("#lb-next").style.display = items.length > 1 ? "grid" : "none";
  }
  function initLightbox() {
    $$("[data-lb-close]").forEach((el) => el.addEventListener("click", closeLightbox));
    const resetZoomPan = () => { STATE.lightbox.zoom = 1; STATE.lightbox.panX = 0; STATE.lightbox.panY = 0; };
    $("#lb-prev").addEventListener("click", () => {
      const n = STATE.lightbox.items.length;
      STATE.lightbox.index = (STATE.lightbox.index - 1 + n) % n;
      resetZoomPan();
      renderLightbox();
    });
    $("#lb-next").addEventListener("click", () => {
      const n = STATE.lightbox.items.length;
      STATE.lightbox.index = (STATE.lightbox.index + 1) % n;
      resetZoomPan();
      renderLightbox();
    });
    $("#lb-zoom-in").addEventListener("click", () => {
      STATE.lightbox.zoom = Math.min(4, +(STATE.lightbox.zoom + 0.4).toFixed(2));
      renderLightbox();
    });
    $("#lb-zoom-out").addEventListener("click", () => {
      STATE.lightbox.zoom = Math.max(0.5, +(STATE.lightbox.zoom - 0.4).toFixed(2));
      if (STATE.lightbox.zoom <= 1.05) { STATE.lightbox.panX = 0; STATE.lightbox.panY = 0; }
      renderLightbox();
    });
    $("#lb-zoom-reset").addEventListener("click", () => {
      resetZoomPan();
      renderLightbox();
    });
    document.addEventListener("keydown", (e) => {
      if (!$("#lightbox").hidden) {
        if (e.key === "Escape") closeLightbox();
        else if (e.key === "ArrowLeft") $("#lb-prev").click();
        else if (e.key === "ArrowRight") $("#lb-next").click();
        else if (e.key === "+" || e.key === "=") $("#lb-zoom-in").click();
        else if (e.key === "-") $("#lb-zoom-out").click();
        else if (e.key === "0") $("#lb-zoom-reset").click();
      } else if (!$("#appendix-modal").hidden && e.key === "Escape") {
        $("#appendix-modal").hidden = true;
      }
    });
    $$("[data-modal-close]").forEach((el) =>
      el.addEventListener("click", () => { $("#appendix-modal").hidden = true; })
    );

    // Wheel zoom, double-click zoom toggle, drag-to-pan (zoomed), horizontal swipe (unzoomed)
    const lbStage = $("#lb-stage");
    const lbImg = $("#lb-img");
    lbStage.addEventListener("wheel", (e) => {
      if ($("#lightbox").hidden) return;
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.25 : -0.25;
      STATE.lightbox.zoom = Math.max(0.5, Math.min(4, +(STATE.lightbox.zoom + delta).toFixed(2)));
      if (STATE.lightbox.zoom <= 1.05) { STATE.lightbox.panX = 0; STATE.lightbox.panY = 0; }
      renderLightbox();
    }, { passive: false });

    lbImg.addEventListener("dblclick", () => {
      if (STATE.lightbox.zoom > 1.1) resetZoomPan();
      else { STATE.lightbox.zoom = 2.2; STATE.lightbox.panX = 0; STATE.lightbox.panY = 0; }
      renderLightbox();
    });

    let lbDrag = null;
    lbStage.addEventListener("pointerdown", (e) => {
      if (e.target.closest("button")) return;
      lbDrag = { x: e.clientX, y: e.clientY, startPanX: STATE.lightbox.panX, startPanY: STATE.lightbox.panY, panning: STATE.lightbox.zoom > 1.05 };
      if (lbDrag.panning) { lbStage.setPointerCapture(e.pointerId); lbImg.style.transition = "none"; }
    });
    lbStage.addEventListener("pointermove", (e) => {
      if (!lbDrag || !lbDrag.panning) return;
      STATE.lightbox.panX = lbDrag.startPanX + (e.clientX - lbDrag.x);
      STATE.lightbox.panY = lbDrag.startPanY + (e.clientY - lbDrag.y);
      renderLightbox();
    });
    const endLbDrag = (e) => {
      if (!lbDrag) return;
      lbImg.style.transition = "";
      if (!lbDrag.panning && STATE.lightbox.items.length > 1) {
        const dx = e.clientX - lbDrag.x;
        if (Math.abs(dx) > 52) {
          if (dx < 0) $("#lb-next").click();
          else $("#lb-prev").click();
        }
      }
      lbDrag = null;
    };
    lbStage.addEventListener("pointerup", endLbDrag);
    lbStage.addEventListener("pointercancel", endLbDrag);
  }

  /* ==================== HOME VIEW (DiffusionPOND Two-Tone Layout) ==================== */
  function renderHome() {
    if (STATE.activeCleanup) { STATE.activeCleanup(); STATE.activeCleanup = null; }
    STATE.seekVideoFn = null;
    STATE.jumpInspectorFn = null;
    populateCaseDropdown(null);
    const navHome = $('[data-nav="home"]');
    if (navHome) navHome.classList.add("active");

    const { meta, cases } = STATE.site;
    const flagshipDefs = [
      {
        id: "11",
        reel: "assets/hero/reel_11.mp4",
        tag: "双臂交接 · 碗身分割 & 椭圆回投",
        title: "双臂递碗盲测 v2.1",
        blurb: "全景 + 双腕三视角，语义分割碗身掩膜、腕部绿线回投与指垫间隙判读。",
      },
      {
        id: "06",
        reel: "assets/hero/reel_06.mp4",
        tag: "只给腕部 · 刻字定标 & 0.038 px",
        title: "从腕部视频求逆解",
        blurb: "画面里只有桌面定位孔，识别 400/+0 刻字建网格，七轴逆解中位误差 0.038 px。",
      },
      {
        id: "05",
        reel: "assets/hero/reel_05.mp4",
        tag: "有遮挡 · 双机位红点 & 九圆环回投",
        title: "同步双机位重建",
        blurb: "A / B 两路画面互补解遮挡，跨视角红点采点、九圆环 3D 穿透投影对齐。",
      },
      {
        id: "08",
        reel: "assets/hero/reel_08.mp4",
        tag: "双视频联合 · 绿膜分割 & 3D 线框箱体",
        title: "共享运动链与指针验证",
        blurb: "外部 + 末端两段独立视频，绿膜分割关节外壳、品红 3D 相机框回投 · 指针 0.72 px。",
      },
    ];
    const flagships = flagshipDefs
      .map((f) => ({ ...I18N.flagship(f.id, f), c: cases.find((x) => x.id === f.id) }))
      .filter((f) => f.c);

    const app = $("#app");
    app.innerHTML = `
      <!-- 1. Centered Academic Hero (#faf9f5) — Restrained & Punchy -->
      <section class="hero-academic">
        <div class="container">
          <h1>${esc(t("hero_h1"))}</h1>
          <p class="h1-sub">${esc(t("hero_sub"))}</p>
          <div class="hero-authors" aria-label="Authors">
            <span>Zhenglin Cheng</span>
            <span class="author-sep" aria-hidden="true">·</span>
            <span>Jun Xie</span>
          </div>
          <div class="hero-pills">
            <a class="resource-pill cobalt" href="#/case/11">${esc(t("hero_cta_cot"))}</a>
            <button class="resource-pill" type="button" id="hero-scroll-cases">${esc(t("hero_cta_cases"))}</button>
          </div>
        </div>
      </section>

      <!-- 2. Full-Bleed Obsidian Flagship Cinema Banner (.cinema-wall) -->
      <section class="cinema-wall" aria-label="代表性高难案例展示">
        <div class="cinema-grid">
          <div class="cinema-feature" id="cinema-feature-box"></div>

          <div class="flagship-rail" id="flagship-rail">
            ${flagships
              .map(
                (f, idx) => `
              <button class="flagship-card ${idx === 0 ? "active" : ""}" type="button" data-flagship-idx="${idx}">
                <div class="flagship-thumb">
                  <img src="${f.c.thumb_webp || f.c.thumb}" alt="${esc(f.title)}" decoding="async" />
                </div>
                <div>
                  <span class="flagship-tag">${esc(f.tag)}</span>
                  <strong>${esc(f.title)}</strong>
                  <p>${esc(f.blurb)}</p>
                </div>
              </button>`
              )
              .join("")}
          </div>
        </div>
      </section>

      <!-- 3. Editorial Band: 3-Step Core Thesis (Ultra-Concise) -->
      <section class="band-ivory">
        <div class="container">
          <h2 class="band-h2">${esc(t("loop_h2"))}</h2>
          <div class="spec-strip cols-3">
            <div class="spec-item">
              <strong>${esc(t("loop_1_t"))}</strong>
              <p>${esc(t("loop_1_p"))}</p>
            </div>
            <div class="spec-item">
              <strong>${esc(t("loop_2_t"))}</strong>
              <p>${esc(t("loop_2_p"))}</p>
            </div>
            <div class="spec-item">
              <strong>${esc(t("loop_3_t"))}</strong>
              <p>${esc(t("loop_3_p"))}</p>
            </div>
          </div>
        </div>
      </section>

      <!-- 4. Editorial Band: 12 Benchmark Cases -->
      <section class="band-ivory" id="sec-cases" style="border-bottom:none">
        <div class="container">
          <h2 class="band-h2">${esc(t("cases_h2"))}</h2>

          <div class="filter-bar">
            <div class="stage-pills" id="stage-pills">
              ${meta.stages
                .map(
                  (st) => `
                <button class="stage-pill ${STATE.filterStage === st.id ? "active" : ""}" data-stage="${st.id}" type="button">
                  ${esc(I18N.stageLabel(st.id, st.label))}
                </button>`
                )
                .join("")}
            </div>
            <div class="search-box">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none"><circle cx="11" cy="11" r="7" stroke="currentColor" stroke-width="2"/><path d="M20 20l-3.5-3.5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
              <input id="case-search" type="search" placeholder="${esc(t("search_ph"))}" value="${esc(STATE.searchQuery)}" />
            </div>
          </div>

          <div id="cases-mount"></div>
        </div>
      </section>

      <!-- 5. Editorial Band: Ground Truth Verification Overview -->
      <section class="band-ivory" id="sec-gt" style="border-bottom:none">
        <div class="container" id="gt-overview-mount"></div>
      </section>

      <!-- 5.5. Editorial Band: BibTeX Citation -->
      <section class="band-ivory" id="sec-cite" style="border-bottom:none;padding-top:0">
        <div class="container">
          <h2 class="band-h2">${esc(t("cite_h2"))}</h2>
          <div class="studio-card cite-card">
            <div class="studio-card-head">
              <span class="mono" style="font-size:12px;color:var(--ink-secondary)">BibTeX</span>
              <button class="s-btn" id="copy-bibtex-btn" type="button">${esc(t("cite_copy"))}</button>
            </div>
            <pre class="bibtex-pre"><code id="bibtex-code">@misc{cheng2026astra3dgrounding,
  author       = {Zhenglin Cheng and Jun Xie},
  title        = {GPT-6.2 Astra 3D Grounding: Millimeter-Level 3D Motion Reasoning from Raw Video Pixels},
  year         = {2026},
  howpublished = {\\url{https://zhenglin-cheng.com/astra6p2_3d_grounding/}}
}</code></pre>
          </div>
        </div>
      </section>

      <!-- 6. Quiet Obsidian Closing Band -->
      <footer class="band-dark-footer">
        <div class="container">
          <div class="footer-bottom-bar" style="margin-top:0;padding-top:0;border-top:none">
            <div>
              <strong style="color:var(--ink-light);font-weight:500">${esc(t("footer_brand"))}</strong>
              <span style="margin-left:12px">Zhenglin Cheng · Jun Xie</span>
              <span style="margin-left:12px">${esc(t("footer_sub"))}</span>
            </div>
            <div style="display:flex;gap:10px;flex-wrap:wrap">
              <button class="cinema-promo-cta" id="open-appendix" type="button" style="padding:6px 14px">${esc(t("footer_appendix"))}</button>
              <a class="cinema-promo-cta" href="#/" onclick="window.scrollTo({top:0,behavior:'smooth'});return false;" style="padding:6px 14px">${esc(t("footer_top"))}</a>
            </div>
          </div>
        </div>
      </footer>
    `;

    renderCasesGrid();
    renderGtOverviewBand();

    let heroObserver = null;
    STATE.activeCleanup = () => { if (heroObserver) { heroObserver.disconnect(); heroObserver = null; } };

    function renderFlagshipStage(idx) {
      const item = flagships[idx];
      if (!item) return;
      const sc = item.c;
      const peekNodes = (sc.cot_nodes || []).slice(0, 3);
      const poster = (meta.hero_posters && meta.hero_posters[sc.id]) || sc.thumb_webp || sc.thumb || "";

      const stageHtml = `
        <div class="cinema-feature-stage reel-stage">
          <video id="hero-reel-video" src="${item.reel}" poster="${poster}" preload="metadata" muted loop playsinline webkit-playsinline autoplay controls></video>
        </div>`;

      const peekHtml = peekNodes.length
        ? `<div class="cinema-cot-peek">
            ${peekNodes
              .map(
                (n, ni) => `
              <a class="cinema-peek-item" href="#/case/${sc.id}" data-jump-cot="${ni}">
                <img src="${n.image?.src_sm || n.image?.src || sc.thumb_webp || sc.thumb}" alt="${esc(I18N.cotLabel(n.short_label))}" decoding="async" />
                <div style="min-width:0">
                  <b>${esc(n.id)} · ${esc(I18N.cotLabel(n.short_label))}</b>
                  <span>${esc(I18N.isEn() ? `Jump directly to Step ${n.id} →` : n.summary)}</span>
                </div>
              </a>`
              )
              .join("")}
          </div>`
        : "";

      $("#cinema-feature-box").innerHTML = `
        ${stageHtml}
        ${peekHtml}
        <div class="cinema-feature-bar">
          <div class="cinema-feature-info">
            <small>${esc(item.tag)}</small>
            <strong>${esc(cTitle(sc))} — ${I18N.isEn() ? esc(cHook(sc)) : `「${esc(sc.hook_question)}」`}</strong>
          </div>
          <a class="cinema-promo-cta" href="#/case/${sc.id}" data-prefetch-case="${sc.id}">
            <span class="cinema-play-dot">▶</span>
            <span>${esc(t("cinema_cta"))}</span>
          </a>
        </div>
      `;

      $$("[data-jump-cot]", $("#cinema-feature-box")).forEach((a) => {
        a.addEventListener("click", () => { STATE.pendingCoTIdx = Number(a.dataset.jumpCot); });
        a.addEventListener("pointerenter", () => prefetchCase(sc.id), { passive: true });
      });

      // Pause Hero video automatically when scrolled out of viewport to save GPU/battery
      if (heroObserver) heroObserver.disconnect();
      const hv = $("#hero-reel-video");
      if (hv && "IntersectionObserver" in window) {
        heroObserver = new IntersectionObserver((entries) => {
          const vis = entries[0]?.isIntersecting;
          if (!vis && !hv.paused) hv.pause();
          else if (vis && hv.paused && !document.hidden) hv.play().catch(() => {});
        }, { threshold: 0.15 });
        heroObserver.observe(hv);
      }

      $$("[data-flagship-idx]").forEach((b, bi) => b.classList.toggle("active", bi === idx));
    }

    $$("[data-flagship-idx]").forEach((btn) => {
      btn.addEventListener("click", () => renderFlagshipStage(Number(btn.dataset.flagshipIdx)));
    });
    renderFlagshipStage(0);

    $("#hero-scroll-cases").addEventListener("click", () => {
      $("#sec-cases").scrollIntoView({ behavior: "smooth", block: "start" });
    });
    $("#open-appendix").addEventListener("click", () => {
      const notesMd = "### 收录与复算口径说明\n\n" + meta.archive_notes.map((n) => `- ${n}`).join("\n") + "\n\n---\n\n" + meta.appendix_md;
      $("#appendix-body").innerHTML = renderMarkdown(notesMd);
      $("#appendix-modal").hidden = false;
    });

    const copyBibBtn = $("#copy-bibtex-btn");
    if (copyBibBtn) {
      copyBibBtn.addEventListener("click", () => {
        const txt = $("#bibtex-code")?.textContent || "";
        if (navigator.clipboard) navigator.clipboard.writeText(txt).catch(() => {});
        copyBibBtn.textContent = t("copied");
        setTimeout(() => { copyBibBtn.textContent = t("cite_copy"); }, 1600);
      });
    }

    $$("#stage-pills .stage-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.filterStage = btn.dataset.stage;
        $$("#stage-pills .stage-pill").forEach((b) => b.classList.toggle("active", b === btn));
        renderCasesGrid();
    renderGtOverviewBand();
      });
    });

    $("#case-search").addEventListener("input", (e) => {
      STATE.searchQuery = e.target.value.trim().toLowerCase();
      renderCasesGrid();
    renderGtOverviewBand();
    });
  }

  function renderCasesGrid() {
    const mount = $("#cases-mount");
    const { meta, cases } = STATE.site;
    const q = STATE.searchQuery;

    const filtered = cases.filter((c) => {
      if (STATE.filterStage !== "all" && c.stage !== STATE.filterStage) return false;
      if (!q) return true;
      const hay = [
        c.id, c.code, c.short_title, cTitle(c), c.hook_question, cHook(c), c.subtitle,
        c.summary, c.answer_summary, c.stage_label, ...(c.steps || []),
      ].join(" ").toLowerCase();
      return hay.includes(q);
    });

    if (!filtered.length) {
      mount.innerHTML = `<div class="studio-card" style="text-align:center;padding:42px;color:var(--ink-muted)">${esc(t("search_empty", { q }))}</div>`;
      return;
    }

    const stagesToShow = meta.stages.filter((s) => s.id !== "all");
    let html = "";
    for (const st of stagesToShow) {
      const group = filtered.filter((c) => c.stage === st.id);
      if (!group.length) continue;
      const colClass = group.length === 1 ? "cols-1" : group.length === 2 || group.length === 4 ? "cols-2" : "";
      html += `
        <section class="stage-group">
          <div class="stage-group-head">
            <h2>${esc(I18N.stageLabel(st.id, st.label))}</h2>
          </div>
          <div class="case-grid ${colClass}">
            ${group.map((c) => renderCaseCard(c)).join("")}
          </div>
        </section>`;
    }
    mount.innerHTML = html;
    $$("[data-prefetch-case]", mount).forEach((el) => {
      el.addEventListener("pointerenter", () => prefetchCase(el.dataset.prefetchCase), { passive: true });
      el.addEventListener("focus", () => prefetchCase(el.dataset.prefetchCase), { passive: true });
    });

    $$(".case-card", mount).forEach((card) => {
      const media = $(".card-media", card);
      const img = media ? $("img", media) : null;
      const overlay = media ? $(".card-media-overlay", media) : null;
      const badge = media ? $(".card-media-badge", media) : null;
      const resetBtn = media ? $(".card-media-reset", media) : null;
      const strip = $(".card-cot-strip", card);
      const thumbs = $$(".card-cot-thumb", card);

      const setCardPreview = (ni) => {
        if (!media || !img) return;
        if (ni === null) {
          img.src = media.dataset.coverSrc || img.src;
          img.alt = media.dataset.coverAlt || "";
          media.classList.remove("is-cot-preview");
          if (overlay) overlay.hidden = true;
          if (strip) strip.classList.remove("has-active");
          thumbs.forEach((tEl) => {
            tEl.classList.remove("is-active");
            tEl.setAttribute("aria-pressed", "false");
          });
          delete card.dataset.activeCot;
          return;
        }
        const th = thumbs[ni];
        if (!th) return;
        const src = th.dataset.cotSrc;
        if (src) img.src = src;
        img.alt = `${th.dataset.cotId || ""} · ${th.dataset.cotLabel || ""}`;
        media.classList.add("is-cot-preview");
        if (badge) badge.textContent = `${th.dataset.cotId || ""} · ${th.dataset.cotLabel || ""}`;
        if (overlay) overlay.hidden = false;
        if (strip) strip.classList.add("has-active");
        thumbs.forEach((tEl, ti) => {
          const active = ti === ni;
          tEl.classList.toggle("is-active", active);
          tEl.setAttribute("aria-pressed", String(active));
        });
        card.dataset.activeCot = String(ni);
      };

      if (strip) {
        strip.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
        });
      }

      thumbs.forEach((th, ni) => {
        th.addEventListener("pointerenter", () => {
          if (!th._preloaded && th.dataset.cotSrc) {
            th._preloaded = true;
            const im = new Image();
            im.src = th.dataset.cotSrc;
          }
        }, { passive: true });

        const toggleThumb = (e) => {
          e.preventDefault();
          e.stopPropagation();
          if (card.dataset.activeCot === String(ni)) setCardPreview(null);
          else setCardPreview(ni);
        };
        th.addEventListener("click", toggleThumb);
        th.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") toggleThumb(e);
        });
      });

      if (resetBtn) {
        const doReset = (e) => {
          e.preventDefault();
          e.stopPropagation();
          setCardPreview(null);
        };
        resetBtn.addEventListener("click", doReset);
        resetBtn.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") doReset(e);
        });
      }

      card.addEventListener("click", () => {
        STATE.pendingCoTIdx = card.dataset.activeCot != null ? Number(card.dataset.activeCot) : null;
      });
    });
  }

  function renderCaseCard(c) {
    const stripNodes = (c.cot_nodes || []).slice(0, 4);
    const gCount = c.gallery_count ?? (c.gallery ? c.gallery.length : 0);
    const coverSrc = c.thumb_webp || c.thumb;
    const resetTitle = I18N.isEn() ? "Back to cover" : "恢复封面图";
    return `
      <a class="case-card" href="#/case/${c.id}" data-prefetch-case="${c.id}">
        <div class="card-header-strip">
          <span><b>${c.id}</b></span>
          ${
            c.gt_badge
              ? `<span class="gt-card-chip ${c.gt_status === "no_gt" ? "is-warn" : ""}">${c.gt_status === "no_gt" ? "○" : "✓"} ${esc(cGtBadge(c))}</span>`
              : `<span>${gCount} ${I18N.isEn() ? "frames" : "图过程"}</span>`
          }
        </div>
        <div class="card-media" data-cover-src="${coverSrc}" data-cover-alt="${esc(cTitle(c))}">
          <img loading="lazy" decoding="async" src="${coverSrc}" alt="${esc(cTitle(c))}" />
          <div class="card-media-overlay" hidden>
            <span class="card-media-badge"></span>
            <span class="card-media-reset" role="button" tabindex="0" aria-label="${esc(resetTitle)}" title="${esc(resetTitle)}">×</span>
          </div>
        </div>
        ${
          stripNodes.length
            ? `<div class="card-cot-strip">
                ${stripNodes
                  .map(
                    (n, ni) => `
                  <div class="card-cot-thumb" role="button" tabindex="0" aria-pressed="false" data-card-cot="${ni}" data-cot-src="${n.image?.src_md || n.image?.src || coverSrc}" data-cot-id="${esc(n.id)}" data-cot-label="${esc(I18N.cotLabel(n.short_label))}" title="${esc(n.id)} · ${esc(I18N.cotLabel(n.short_label))}">
                    <img loading="lazy" decoding="async" src="${n.image?.src_sm || n.image?.src || coverSrc}" alt="${esc(I18N.cotLabel(n.short_label))}" />
                    <span>${esc(n.id)}</span>
                  </div>`
                  )
                  .join("")}
              </div>`
            : ""
        }
        <div class="card-body">
          <h3>${esc(cTitle(c))}</h3>
          <div class="card-hook">${I18N.isEn() ? esc(cHook(c)) : `「${esc(c.hook_question)}」`}</div>
          <div class="card-footer" style="margin-top:auto">
            <div class="metric-chip">
              <small>${esc(cMetricLbl(c))}</small>
              <strong>${esc(c.highlight_metric.value)}</strong>
            </div>
            <span class="card-cta">${esc(t("card_cta"))}</span>
          </div>
        </div>
      </a>
    `;
  }

  function renderGtOverviewBand() {
    const mount = $("#gt-overview-mount");
    const gt = STATE.site && STATE.site.gt_overview;
    if (!mount || !gt) return;
    const cases = STATE.site.cases || [];

    const filters = [
      { id: "all", label: t("gt_f_all"), ids: null },
      { id: "arm", label: t("gt_f_arm"), ids: ["01", "02", "03", "04", "05", "06"] },
      { id: "model", label: t("gt_f_model"), ids: ["07", "08"] },
      { id: "bowl", label: t("gt_f_bowl"), ids: ["10", "11", "12"] },
      { id: "special", label: t("gt_f_spec"), ids: ["01", "12"] },
    ];

    function paintRows() {
      const activeF = filters.find((f) => f.id === STATE.gtFilter) || filters[0];
      const rows = (gt.cases_summary || []).filter((r) => !activeF.ids || activeF.ids.includes(r.id));
      const tbody = $("#gt-overview-tbody", mount);
      if (!tbody) return;
      tbody.innerHTML = rows
        .map((r) => {
          const cs = cases.find((x) => x.id === r.id);
          const isWarn = r.status === "no_gt";
          const statusShort = isWarn ? t("gt_status_warn") : r.status === "physics_verified" ? t("gt_status_phys") : t("gt_status_ok");
          const rowTitle = cs ? cTitle(cs) : r.local_version;
          const rowHead = cs ? cGtHead(cs) : r.headline;
          const rowPair = cs ? I18N.caseField(cs, "gt_pairing", r.pairing_note) : r.pairing_note;
          return `
            <tr>
              <td>
                <a class="gt-case-link" href="#/case/${r.id}" data-open-gt="${r.id}">
                  <span class="mono" style="color:var(--cobalt);margin-right:6px">${r.id}</span>${esc(rowTitle)}
                </a>
              </td>
              <td><span class="gt-status-pill ${isWarn ? "warn" : "ok"}">${esc(statusShort)}</span></td>
              <td class="gt-metric-cell">${esc(rowHead)}</td>
              <td class="gt-note-cell">${esc(rowPair)}</td>
              <td style="text-align:right;white-space:nowrap">
                <a class="s-btn" href="#/case/${r.id}" data-open-gt="${r.id}">${esc(t("gt_detail_btn"))}</a>
              </td>
            </tr>`;
        })
        .join("");

      $$("[data-open-gt]", tbody).forEach((a) => {
        a.addEventListener("pointerenter", () => prefetchCase(a.dataset.openGt), { passive: true });
        a.addEventListener("click", () => { STATE.pendingDocTab = "gt"; });
      });
    }

    mount.innerHTML = `
      <h2 class="band-h2">${esc(t("gt_h2"))}</h2>
      <p class="sec-desc" style="margin-bottom:20px">${esc(t("gt_summary"))}</p>

      <div class="studio-card">
        <div class="studio-card-head">
          <div class="seg-tray" id="gt-filter-pills">
            ${filters
              .map(
                (f) => `<button class="s-btn ${STATE.gtFilter === f.id ? "active" : ""}" type="button" data-gt-filter="${f.id}">${esc(f.label)}</button>`
              )
              .join("")}
          </div>
          <span class="mono" style="font-size:11.5px;color:var(--ink-muted)">${esc(t("gt_meta", { date: gt.date }))}</span>
        </div>

        <div class="table-scroll-wrap">
          <table class="gt-table gt-overview-table">
            <thead>
              <tr>
                <th>${esc(t("gt_th_case"))}</th>
                <th>${esc(t("gt_th_status"))}</th>
                <th>${esc(t("gt_th_result"))}</th>
                <th>${esc(t("gt_th_note"))}</th>
                <th style="text-align:right">${esc(t("gt_th_detail"))}</th>
              </tr>
            </thead>
            <tbody id="gt-overview-tbody"></tbody>
          </table>
        </div>
      </div>
    `;

    $$("[data-gt-filter]", mount).forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.gtFilter = btn.dataset.gtFilter;
        $$("[data-gt-filter]", mount).forEach((b) => b.classList.toggle("active", b === btn));
        paintRows();
      });
    });
    paintRows();
  }

  function renderHandoverCompare(list) {
    const rows = list
      .map((item) => {
        const pct = (f) => ((f / item.total_frames) * 100).toFixed(2);
        const carryLeft = pct(item.lift.frame);
        const carryWidth = pct(item.lowered.frame - item.lift.frame);
        const sharedLeft = pct(item.shared.frame);
        const sharedWidth = pct(item.release.frame - item.shared.frame);
        return `
          <div class="tl-row">
            <div class="tl-row-head">
              <a href="#/case/${item.case_id}">${esc(item.name)} <span style="color:var(--cobalt);font-size:13px">→ 进入分析</span></a>
              <div class="tl-row-stats">
                <span>峰值速率: ${esc(item.v_peak)}</span>
                <span>倾角 β: ${esc(item.beta_range)}</span>
                <span>24 fps · 0–${item.total_frames} 帧</span>
              </div>
            </div>
            <div class="tl-bar-wrap">
              <div class="tl-bar-bg">
                <div class="tl-seg-carry" style="left:${carryLeft}%;width:${carryWidth}%"></div>
                <div class="tl-seg-shared" style="left:${sharedLeft}%;width:${sharedWidth}%"></div>
              </div>
              <div class="tl-pin" style="left:${pct(item.lift.frame)}%">
                <span class="tl-pin-label">离桌 f${item.lift.frame}</span>
                <span class="tl-pin-dot" style="background:#0071e3"></span>
              </div>
              <div class="tl-pin" style="left:${pct(item.shared.frame)}%">
                <span class="tl-pin-label">共持 f${item.shared.frame}</span>
                <span class="tl-pin-dot" style="background:#d97706"></span>
              </div>
              <div class="tl-pin pin-bottom" style="left:${pct(item.release.frame)}%">
                <span class="tl-pin-dot" style="background:#c9302c"></span>
                <span class="tl-pin-label">松爪 f${item.release.frame}</span>
              </div>
              <div class="tl-pin pin-high" style="left:${pct(item.beta_zero.frame)}%">
                <span class="tl-pin-label" style="color:var(--pos)">β=0 f${item.beta_zero.label}</span>
                <span class="tl-pin-stem"></span>
                <span class="tl-pin-dot" style="background:#157347"></span>
              </div>
              <div class="tl-pin pin-bottom" style="left:${pct(item.lowered.frame)}%">
                <span class="tl-pin-dot" style="background:#6d28d9"></span>
                <span class="tl-pin-label">落桌 f${item.lowered.frame}</span>
              </div>
            </div>
          </div>
        `;
      })
      .join("");

    return `
      <div class="studio-card" style="margin-top:18px">
        <div class="studio-card-head">
          <div class="studio-card-title"><span class="cobalt-dot"></span><span>Case 10 (v1) vs Case 11 (v2.1) 关键交接帧位对照</span></div>
          <span class="mono" style="font-size:11.5px;color:var(--ink-muted)">24 fps · 0–252 帧</span>
        </div>
        <div class="compare-body">
          <p class="compare-sub">第 143 帧在首版对应 1 号爪松开，在 v2.1 对应双爪共持开始；两版盲测均一致捕获到<strong>松爪之后才出现碗沿倾斜 β 过零反转</strong>的物理延迟。</p>
          <div class="timeline-track-list">${rows}</div>
        </div>
      </div>
    `;
  }

  /* ==================== CASE STUDIO VIEW (With Floating Frosted Sidebar) ==================== */
  async function renderCase(caseId) {
    if (STATE.activeCleanup) { STATE.activeCleanup(); STATE.activeCleanup = null; }
    const cleanups = [];
    STATE.activeCleanup = () => cleanups.forEach((fn) => { try { fn(); } catch (_) {} });
    STATE.seekVideoFn = null;
    STATE.jumpInspectorFn = null;

    const cases = STATE.site.cases;
    const idx = cases.findIndex((c) => c.id === caseId);
    if (idx < 0) { renderHome(); return; }
    const stub = cases[idx];
    const prevCase = idx > 0 ? cases[idx - 1] : null;
    const nextCase = idx < cases.length - 1 ? cases[idx + 1] : null;

    populateCaseDropdown(stub.id);
    const navHome = $('[data-nav="home"]');
    if (navHome) navHome.classList.remove("active");
    window.scrollTo({ top: 0, behavior: "instant" });

    const app = $("#app");
    if (!STATE.caseCache[caseId]) {
      app.innerHTML = `<div class="loading-shell"><div class="spinner"></div><p>正在加载 Case ${esc(caseId)} · ${esc(stub.short_title)}…</p></div>`;
    }

    const c = await loadCaseDetail(caseId);
    const [trajData, pointsData] = await Promise.all([
      loadJsonCached(`data/traj_${c.id}.json`, STATE.trajCache),
      c.has_points ? loadJsonCached(`data/points_${c.id}.json`, STATE.pointsCache) : Promise.resolve(null),
    ]);
    // Guard against rapid route switches while fetching
    if (window.location.hash !== `#/case/${caseId}`) return;

    const ch3Mobile = c.has_cot_lab ? t("m_ch3_lab") : c.has_rim_lab ? t("m_ch3_rim") : c.two_version_compare ? t("m_ch3_cmp") : c.overlay_type === "svg" ? t("m_ch3_svg") : t("m_ch3_img");
    const ch3Nav = c.has_cot_lab ? t("nav_ch3_lab") : c.has_rim_lab ? t("nav_ch3_rim") : c.two_version_compare ? t("nav_ch3_cmp") : c.overlay_type === "svg" ? t("nav_ch3_svg") : t("nav_ch3_img");
    const ch3H2 = c.has_cot_lab ? t("ch3_h2_lab") : c.has_rim_lab ? t("ch3_h2_rim") : c.two_version_compare ? t("ch3_h2_cmp") : c.overlay_type === "svg" ? t("ch3_h2_svg") : t("ch3_h2_img");
    const ch3Desc = c.has_cot_lab ? t("ch3_desc_lab") : c.has_rim_lab ? t("ch3_desc_rim") : c.two_version_compare ? t("ch3_desc_cmp") : c.overlay_type === "svg" ? t("ch3_desc_svg") : t("ch3_desc_img");

    app.innerHTML = `
      <!-- Mobile / Tablet Sticky Chapter Navigation Bar (shown when <= 1120px) -->
      <nav class="mobile-chapter-bar" aria-label="Chapter Navigation">
        <div class="mobile-chapter-inner">
          <button class="m-chap-pill active" type="button" data-scroll="sec-cot"><b>01</b> ${esc(t("m_ch1"))}</button>
          <button class="m-chap-pill" type="button" data-scroll="sec-studio"><b>02</b> ${esc(t("m_ch2"))}</button>
          <button class="m-chap-pill" type="button" data-scroll="sec-reproj"><b>03</b> ${esc(ch3Mobile)}</button>
          <button class="m-chap-pill" type="button" data-scroll="sec-docs"><b>04</b> ${esc(t("m_ch4"))}</button>
        </div>
      </nav>

      <div class="case-shell">
        <!-- Frosted Floating Sidebar (4 Crystal-Clear Chapters) -->
        <aside class="side-rail">
          <div class="side-nav-card">
            <div class="side-nav-top">
              <span>CASE ${c.id} · ${idx + 1}/${cases.length}</span>
              <span id="side-pct">0%</span>
            </div>
            <div class="side-progress-track">
              <div class="side-progress-fill" id="side-progress-fill"></div>
            </div>
            <nav class="side-nav-links">
              <a class="side-nav-link active" href="javascript:void(0)" data-scroll="sec-cot"><span class="sn-num">01</span><span>${esc(t("nav_ch1"))}</span></a>
              <a class="side-nav-link" href="javascript:void(0)" data-scroll="sec-studio"><span class="sn-num">02</span><span>${esc(t("nav_ch2"))}</span></a>
              <a class="side-nav-link" href="javascript:void(0)" data-scroll="sec-reproj"><span class="sn-num">03</span><span>${esc(ch3Nav)}</span></a>
              <a class="side-nav-link" href="javascript:void(0)" data-scroll="sec-docs"><span class="sn-num">04</span><span>${esc(t("nav_ch4"))}</span></a>
            </nav>
          </div>
        </aside>

        <div class="case-main">
          <!-- Quiet, Restrained Case Hero -->
          <section class="case-hero-box">
            <div class="case-breadcrumb">
              <a class="back-link" href="#/">${esc(t("back_all"))}</a>
              <div class="case-pager">
                ${prevCase ? `<a class="pill-btn" href="#/case/${prevCase.id}">← ${prevCase.id} ${esc(cTitle(prevCase))}</a>` : ""}
                ${nextCase ? `<a class="pill-btn" href="#/case/${nextCase.id}">${nextCase.id} ${esc(cTitle(nextCase))} →</a>` : ""}
              </div>
            </div>

            <h1>${esc(cTitle(c))}</h1>
            <div class="hero-hook-quote">
              <span>${esc(cHook(c))}</span>
            </div>

            ${
              c.gt
                ? `<button class="gt-hero-strip ${c.gt.status === "no_gt" ? "is-warn" : ""}" id="hero-gt-jump" type="button">
                    <span class="gt-status-pill ${c.gt.status === "no_gt" ? "warn" : "ok"}">${esc(c.gt.status === "no_gt" ? t("hero_gt_warn") : c.gt.status === "physics_verified" ? t("hero_gt_phys") : t("hero_gt_ok"))}</span>
                    <span class="gt-hero-text">${esc(cGtHead(c))}</span>
                    <span class="gt-hero-cta">${esc(c.gt.svg_chart ? t("hero_gt_cta_curve") : t("hero_gt_cta"))}</span>
                  </button>`
                : ""
            }
          </section>

          <!-- CHAPTER 01: 3D COVERFLOW VISUAL CoT (Curated Steps + All N Session Frames) -->
          <section class="case-section" id="sec-cot">
            <div class="sec-head">
              <h2>${esc(t("ch1_h2"))}</h2>
              <p class="sec-desc">${esc(t("ch1_desc"))}</p>
            </div>
            <div class="studio-card cot-studio" id="cot-3d-mount"></div>
          </section>

          <!-- CHAPTER 02: UNIFIED VIDEO <-> LIVE 3D TRAJECTORY -->
          <section class="case-section" id="sec-studio">
            <div class="sec-head">
              <h2>${esc(t("ch2_h2"))}</h2>
              <p class="sec-desc">${esc(c.id === "09" ? t("ch2_desc_09") : t("ch2_desc"))}</p>
            </div>
            <div class="studio-card" id="sync-studio-mount"></div>
          </section>

          <!-- CHAPTER 03: INTERACTIVE BEFORE/AFTER CURTAIN WIPE OR 3-CAM LAB -->
          <section class="case-section" id="sec-reproj">
            <div class="sec-head">
              <h2>${esc(ch3H2)}</h2>
              <p class="sec-desc">${esc(ch3Desc)}</p>
            </div>
            <div class="studio-card" id="reproj-mount"></div>
          </section>

          <!-- CHAPTER 04: UNIFIED GT VERIFICATION, DEEP READING & CODE -->
          <section class="case-section" id="sec-docs">
            <div class="sec-head">
              <h2>${esc(t("ch4_h2"))}</h2>
            </div>
            <div class="studio-card" id="docs-mount"></div>
          </section>
        </div>
      </div>

      <footer class="band-dark-footer">
        <div class="container">
          <div class="footer-bottom-bar" style="margin-top:0;padding-top:0;border-top:none">
            <span>${c.id} · ${esc(cTitle(c))} · 6.2 Astra 3D Grounding</span>
            <div style="display:flex;gap:8px;flex-wrap:wrap">
              ${prevCase ? `<a class="cinema-promo-cta" style="padding:6px 13px" href="#/case/${prevCase.id}">${esc(t("prev_case"))}${esc(cTitle(prevCase))}</a>` : ""}
              <a class="cinema-promo-cta" style="padding:6px 13px" href="#/">${esc(t("all_cases"))}</a>
              ${nextCase ? `<a class="cinema-promo-cta" style="padding:6px 13px" href="#/case/${nextCase.id}">${esc(t("next_case"))}${esc(cTitle(nextCase))} →</a>` : ""}
            </div>
          </div>
        </div>
      </footer>
    `;

    // Smooth sidebar scrolling + live scroll progress tracker
    $$("[data-scroll]").forEach((link) => {
      link.addEventListener("click", () => {
        const target = document.getElementById(link.dataset.scroll);
        if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });

    const secIds = ["sec-cot", "sec-studio", "sec-reproj", "sec-docs"];
    const onScroll = () => {
      const docH = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      const pct = Math.min(100, Math.max(0, Math.round((window.scrollY / docH) * 100)));
      const pctEl = $("#side-pct");
      const fillEl = $("#side-progress-fill");
      if (pctEl) pctEl.textContent = `${pct}%`;
      if (fillEl) fillEl.style.width = `${pct}%`;

      let activeSec = secIds[0];
      for (const id of secIds) {
        const el = document.getElementById(id);
        if (el && el.getBoundingClientRect().top <= 160) activeSec = id;
      }
      $$(".side-nav-link, .m-chap-pill").forEach((a) => {
        const isAct = a.dataset.scroll === activeSec;
        a.classList.toggle("active", isAct);
      });
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
    cleanups.push(() => window.removeEventListener("scroll", onScroll));

    // Mount all 4 streamlined interactive chapters
    const c0 = mountCoT3DStudio(c);
    if (c0) cleanups.push(c0);

    const c2 = mountSyncVideoStudio(c, trajData);
    if (c2) cleanups.push(c2);

    const c3 = mountReprojLab(c, pointsData);
    if (c3) cleanups.push(c3);
    const docsApi = mountDocsTabs(c);

    const heroGtBtn = $("#hero-gt-jump");
    if (heroGtBtn && docsApi) {
      heroGtBtn.addEventListener("click", () => {
        docsApi.activate("gt");
        const sec = document.getElementById("sec-docs");
        if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }

    if (STATE.pendingDocTab && docsApi) {
      const targetTab = STATE.pendingDocTab;
      STATE.pendingDocTab = null;
      docsApi.activate(targetTab);
      requestAnimationFrame(() => {
        const sec = document.getElementById("sec-docs");
        if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
  }

  /* ==================== MODULE 1: Interactive 3D CSS Coverflow CoT (Curated Steps + All N Session Frames) ==================== */
  function mountCoT3DStudio(c) {
    const mount = $("#cot-3d-mount");
    const curatedNodes = c.cot_nodes || [];
    if (!mount || !curatedNodes.length) return null;

    const fullNodes = (c.gallery || []).map((g, gi) => ({
      id: g.id,
      short_label: g.milestone_caption ? (g.milestone_label || g.label) : g.label,
      phase: g.milestone_caption ? `关键里程碑 · 第 ${gi + 1}/${c.gallery.length} 张` : `会话过程帧 · 第 ${gi + 1}/${c.gallery.length} 张`,
      metric: `图 ${g.id}`,
      summary: g.milestone_caption || `模型在会话第 ${gi + 1} 步查看或生成的中间标定/分割画面。`,
      detail_md: g.milestone_caption
        ? `### ${g.milestone_label || g.label}\n\n${g.milestone_caption}`
        : `会话第 **${gi + 1}** 张原始过程图（共 ${c.gallery.length} 张）。可点击大图 4× 放大检视，或切回「关键步骤」查看结构化 CoT 主链。`,
      image: { src: g.src, src_md: g.src_md || g.src, src_sm: g.src_sm || g.src, caption: g.milestone_caption || `${c.short_title} · ${g.label}`, label: g.label },
      jump_frame: null,
      is_milestone: !!g.milestone_caption,
    }));

    let viewMode = "curated"; // "curated" | "full"
    let activeIdx = 0;
    if (STATE.pendingCoTIdx !== null && STATE.pendingCoTIdx >= 0 && STATE.pendingCoTIdx < curatedNodes.length) {
      activeIdx = STATE.pendingCoTIdx;
    }
    STATE.pendingCoTIdx = null;
    let autoTimer = null;
    const isOneBased = c.id === "09";
    const cardPool = new Map(); // Persistent DOM nodes for silky 60fps CSS 3D glide!
    let stripBuiltMode = null;

    const activeList = () => (viewMode === "full" && fullNodes.length ? fullNodes : curatedNodes);

    mount.innerHTML = `
      <div class="studio-card-head">
        <div class="cot-chain-bar" id="cf-top-chain"></div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <div class="seg-tray">
            <button class="s-btn active" id="cf-mode-curated" type="button">${esc(t("cf_curated"))} (${curatedNodes.length})</button>
            ${fullNodes.length > curatedNodes.length ? `<button class="s-btn" id="cf-mode-full" type="button">${esc(t("cf_full"))} (${fullNodes.length})</button>` : ""}
          </div>
          <button class="s-btn" id="cf-autoplay" type="button">${esc(t("cf_autoplay"))}</button>
        </div>
      </div>

      <div class="cf-stage-wrap" id="cf-stage-wrap">
        <button class="cf-arrow-btn cf-prev" id="cf-prev" type="button" aria-label="上一步">‹</button>
        <div class="cf-viewport" id="cf-viewport"></div>
        <button class="cf-arrow-btn cf-next" id="cf-next" type="button" aria-label="下一步">›</button>
      </div>

      <div class="cf-caption-dock" id="cf-caption-dock">
        <div class="cf-caption-top" id="cf-caption-top"></div>
        <div class="cf-scrubber-row">
          <span class="mono" id="cf-counter" style="font-size:11px;color:var(--ink-muted)">1 / ${curatedNodes.length}</span>
          <input id="cf-range" type="range" min="0" max="${curatedNodes.length - 1}" value="${activeIdx}" />
        </div>
        <div class="cf-mini-strip" id="cf-mini-strip"></div>
        <div id="cf-detail-slot"></div>
      </div>
    `;

    const topChain = $("#cf-top-chain", mount);
    const viewport = $("#cf-viewport", mount);
    const captionTop = $("#cf-caption-top", mount);
    const counterEl = $("#cf-counter", mount);
    const rangeEl = $("#cf-range", mount);
    const miniStrip = $("#cf-mini-strip", mount);
    const detailSlot = $("#cf-detail-slot", mount);
    const playBtn = $("#cf-autoplay", mount);
    const modeCuratedBtn = $("#cf-mode-curated", mount);
    const modeFullBtn = $("#cf-mode-full", mount);

    function openCurrentLightbox() {
      const list = activeList();
      const items = list
        .filter((x) => x.image && x.image.src)
        .map((x) => ({ src: x.image.src, caption: `${x.id} · ${x.short_label} — ${x.summary}` }));
      openLightbox(items, activeIdx);
    }

    function renderTopChain() {
      if (viewMode === "full") {
        topChain.innerHTML = `<span class="mono" style="font-size:12px;color:var(--ink-secondary)">${esc(t("cf_full_hint", { n: fullNodes.length }))}</span>`;
        return;
      }
      if (!topChain.dataset.built) {
        topChain.dataset.built = "1";
        topChain.innerHTML = curatedNodes
          .map(
            (n, i) => `
          ${i > 0 ? `<span class="cot-arrow-sep">→</span>` : ""}
          <button class="cot-step-pill" style="--cot-color:${cotNodeColor(i)}" data-cf-pill="${i}" type="button">
            <span class="cot-step-letter">${esc(n.id)}</span>
            <span>${esc(I18N.cotLabel(n.short_label))}</span>
          </button>`
          )
          .join("");
        $$("[data-cf-pill]", topChain).forEach((b) =>
          b.addEventListener("click", () => { stopAuto(); goTo(Number(b.dataset.cfPill)); })
        );
      }
      $$("[data-cf-pill]", topChain).forEach((b) => {
        const isAct = Number(b.dataset.cfPill) === activeIdx;
        b.classList.toggle("active", isAct);
        if (isAct) b.scrollIntoView({ behavior: "smooth", inline: "nearest", block: "nearest" });
      });
    }

    function cardTransform(offset, compact, dragBiasPct = 0) {
      const eff = offset + dragBiasPct;
      const abs = Math.abs(eff);
      const tx = eff * (compact ? 42 : 56);
      const tz = Math.max(-280, 40 - abs * 145);
      const ry = Math.max(-32, Math.min(32, -eff * (compact ? 22 : 28)));
      const sc = Math.max(0.66, 1 - abs * 0.155);
      const op = abs > 2.2 ? 0 : abs < 0.05 ? 1 : abs < 1.15 ? 0.78 : (compact ? 0 : 0.36);
      const zIdx = Math.round(24 - abs * 6);
      return { tx, tz, ry, sc, op, zIdx };
    }

    function clearCardPool() {
      cardPool.forEach((el) => el.remove());
      cardPool.clear();
    }

    function updateCards(dragBiasPct = 0, instant = false) {
      const list = activeList();
      const compact = window.innerWidth <= 640;
      const wanted = new Set();

      for (let offset = -2; offset <= 2; offset++) {
        const idx = activeIdx + offset;
        if (idx < 0 || idx >= list.length) continue;
        wanted.add(idx);

        let card = cardPool.get(idx);
        if (!card) {
          const n = list[idx];
          const col = viewMode === "full" ? (n.is_milestone ? "#0071e3" : "#64748b") : cotNodeColor(idx);
          const cardSrc = n.image?.src_md || n.image?.src || c.thumb_webp || c.thumb;
          card = document.createElement("div");
          card.className = "cf-card";
          card.dataset.cfCard = String(idx);
          card.style.setProperty("--cot-color", col);
          card.innerHTML = `
            <div class="cf-card-img">
              <img src="${cardSrc}" alt="${esc(I18N.cotLabel(n.short_label))}" draggable="false" decoding="async" />
              <span class="cf-card-badge"><b>${esc(n.id)}</b>${esc(I18N.cotLabel(n.short_label))}</span>
              <span class="cf-zoom-hint">${esc(t("cf_zoom_hint"))}</span>
            </div>
            <div class="cf-card-bar">
              <strong>${esc(n.image?.label || n.id)}</strong>
              <span>${esc(n.summary)}</span>
            </div>`;
          card.addEventListener("click", () => {
            if (dragMoved) return;
            if (idx === activeIdx) openCurrentLightbox();
            else { stopAuto(); goTo(idx); }
          });
          // Enter smoothly from slightly outside its target side
          const entryOff = offset === 0 ? 0 : offset > 0 ? offset + 0.6 : offset - 0.6;
          const et = cardTransform(entryOff, compact, 0);
          card.style.transition = "none";
          card.style.transform = `translate3d(${et.tx}%, 0, ${et.tz}px) rotateY(${et.ry}deg) scale(${et.sc})`;
          card.style.opacity = "0";
          viewport.appendChild(card);
          card.offsetWidth; // commit initial frame so CSS transition glides cleanly
          card.style.transition = "";
          cardPool.set(idx, card);
        }

        const tf = cardTransform(offset, compact, dragBiasPct);
        card.style.transition = instant ? "none" : "";
        card.style.transform = `translate3d(${tf.tx}%, 0, ${tf.tz}px) rotateY(${tf.ry}deg) scale(${tf.sc})`;
        card.style.opacity = String(tf.op);
        card.style.zIndex = String(tf.zIdx);
        card.classList.toggle("is-center", offset === 0);
      }

      // Fade out & prune cards outside +-2
      for (const [idx, el] of cardPool.entries()) {
        if (!wanted.has(idx)) {
          const dir = idx < activeIdx ? -3 : 3;
          const tf = cardTransform(dir, compact, 0);
          el.style.transform = `translate3d(${tf.tx}%, 0, ${tf.tz}px) rotateY(${tf.ry}deg) scale(${tf.sc})`;
          el.style.opacity = "0";
          el.style.pointerEvents = "none";
          cardPool.delete(idx);
          setTimeout(() => el.remove(), 380);
        }
      }

      // Prefetch +-2 neighbor WebP images
      for (const delta of [-2, -1, 1, 2]) {
        const ni = activeIdx + delta;
        if (ni >= 0 && ni < list.length) {
          const pSrc = list[ni].image?.src_md || list[ni].image?.src;
          if (pSrc) { const im = new Image(); im.src = pSrc; }
        }
      }
    }

    function ensureMiniStrip() {
      if (stripBuiltMode === viewMode) return;
      stripBuiltMode = viewMode;
      const list = activeList();
      rangeEl.max = String(Math.max(0, list.length - 1));
      miniStrip.innerHTML = list
        .map(
          (item, i) => `
        <button class="cf-mini-thumb" data-cf-thumb="${i}" type="button" title="${esc(item.short_label)}">
          <img loading="lazy" decoding="async" src="${item.image?.src_sm || item.image?.src || c.thumb_webp || c.thumb}" alt="${esc(item.id)}" />
          <span>${esc(item.id)}</span>
        </button>`
        )
        .join("");
      $$("[data-cf-thumb]", miniStrip).forEach((b) =>
        b.addEventListener("click", () => { stopAuto(); goTo(Number(b.dataset.cfThumb)); })
      );
    }

    function renderCaptionDock() {
      ensureMiniStrip();
      const list = activeList();
      const n = list[activeIdx];
      const col = viewMode === "full" ? (n.is_milestone ? "#0071e3" : "#64748b") : cotNodeColor(activeIdx);
      const hasFrame = n.jump_frame !== undefined && n.jump_frame !== null;
      const dispF = hasFrame ? n.jump_frame : 0;
      const seekF = isOneBased ? Math.max(0, dispF - 1) : dispF;

      captionTop.innerHTML = `
        <div class="cf-caption-main">
          <span class="cot-big-letter" style="background:${col}">${esc(n.id)}</span>
          <p><strong style="margin-right:8px">${esc(I18N.cotLabel(n.short_label))}</strong>${esc(n.summary)}</p>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
          ${hasFrame ? `<button class="s-btn" id="cf-jump-vid" type="button">${esc(t("cf_jump_vid"))}${dispF}</button>` : ""}
          <button class="s-btn" id="cf-open-lb" type="button">${esc(t("cf_open_lb"))}</button>
        </div>
      `;
      $("#cf-open-lb", captionTop).addEventListener("click", openCurrentLightbox);
      const jv = $("#cf-jump-vid", captionTop);
      if (jv) {
        jv.addEventListener("click", () => {
          const sec = document.getElementById("sec-studio");
          if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
          if (STATE.seekVideoFn) STATE.seekVideoFn(seekF);
        });
      }

      counterEl.textContent = `${activeIdx + 1} / ${list.length}`;
      rangeEl.value = String(activeIdx);

      $$("[data-cf-thumb]", miniStrip).forEach((b) => {
        const isAct = Number(b.dataset.cfThumb) === activeIdx;
        b.classList.toggle("active", isAct);
        if (isAct) b.scrollIntoView({ behavior: "smooth", inline: "nearest", block: "nearest" });
      });

      const wasOpen = !!$("details.cot-detail-fold[open]", detailSlot);
      detailSlot.innerHTML =
        viewMode === "curated"
          ? `<details class="cot-detail-fold" ${wasOpen ? "open" : ""}>
              <summary>${esc(t("cf_detail_fold"))}</summary>
              <div class="cot-detail-fold-inner prose cot-detail-prose">${renderMarkdown(n.detail_md)}</div>
            </details>`
          : "";
    }

    rangeEl.addEventListener("input", () => { stopAuto(); goTo(Number(rangeEl.value)); });

    function goTo(idx) {
      const list = activeList();
      activeIdx = (idx + list.length) % list.length;
      renderTopChain();
      updateCards(0, false);
      renderCaptionDock();
    }

    function stopAuto() {
      if (autoTimer) {
        clearInterval(autoTimer);
        autoTimer = null;
        playBtn.classList.remove("active");
        playBtn.textContent = t("cf_autoplay");
      }
    }

    $("#cf-prev", mount).addEventListener("click", () => { stopAuto(); goTo(activeIdx - 1); });
    $("#cf-next", mount).addEventListener("click", () => { stopAuto(); goTo(activeIdx + 1); });
    playBtn.addEventListener("click", () => {
      if (autoTimer) stopAuto();
      else {
        playBtn.classList.add("active");
        playBtn.textContent = t("cf_pause");
        autoTimer = setInterval(() => goTo(activeIdx + 1), viewMode === "full" ? 1300 : 2600);
      }
    });

    modeCuratedBtn.addEventListener("click", () => {
      if (viewMode === "curated") return;
      stopAuto();
      viewMode = "curated";
      topChain.dataset.built = "";
      clearCardPool();
      modeCuratedBtn.classList.add("active");
      if (modeFullBtn) modeFullBtn.classList.remove("active");
      goTo(0);
    });
    if (modeFullBtn) {
      modeFullBtn.addEventListener("click", () => {
        if (viewMode === "full") return;
        stopAuto();
        viewMode = "full";
        topChain.dataset.built = "";
        clearCardPool();
        modeFullBtn.classList.add("active");
        modeCuratedBtn.classList.remove("active");
        goTo(0);
      });
    }

    // Live tactile drag follow + momentum snap on 3D stage
    let dragStartX = null, dragMoved = false;
    viewport.addEventListener("pointerdown", (e) => {
      dragStartX = e.clientX;
      dragMoved = false;
    });
    viewport.addEventListener("pointermove", (e) => {
      if (dragStartX === null) return;
      const dx = e.clientX - dragStartX;
      if (Math.abs(dx) > 10) {
        dragMoved = true;
        const bias = Math.max(-0.55, Math.min(0.55, dx / 260));
        updateCards(bias, true);
      }
    });
    const finishDrag = (e) => {
      if (dragStartX === null) return;
      const dx = e.clientX - dragStartX;
      dragStartX = null;
      if (Math.abs(dx) > 48) {
        stopAuto();
        goTo(dx < 0 ? activeIdx + 1 : activeIdx - 1);
      } else if (dragMoved) {
        updateCards(0, false);
      }
      setTimeout(() => { dragMoved = false; }, 30);
    };
    viewport.addEventListener("pointerup", finishDrag);
    viewport.addEventListener("pointercancel", finishDrag);

    // Trackpad 2-finger horizontal swipe / Shift+Wheel stepping
    let lastWheelAt = 0;
    viewport.addEventListener("wheel", (e) => {
      const horiz = Math.abs(e.deltaX) > Math.abs(e.deltaY) * 1.15 ? e.deltaX : (e.shiftKey ? e.deltaY : 0);
      if (Math.abs(horiz) < 12) return;
      e.preventDefault();
      const now = Date.now();
      if (now - lastWheelAt < 240) return;
      lastWheelAt = now;
      stopAuto();
      goTo(horiz > 0 ? activeIdx + 1 : activeIdx - 1);
    }, { passive: false });

    const onResizeCf = () => updateCards(0, true);
    window.addEventListener("resize", onResizeCf);

    // Keyboard ArrowLeft / ArrowRight when Lightbox is closed
    const onKey = (e) => {
      if (!$("#lightbox").hidden || !$("#appendix-modal").hidden) return;
      if (document.activeElement && ["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
      if (e.key === "ArrowLeft") { stopAuto(); goTo(activeIdx - 1); }
      else if (e.key === "ArrowRight") { stopAuto(); goTo(activeIdx + 1); }
    };
    window.addEventListener("keydown", onKey);

    goTo(activeIdx);
    return () => {
      stopAuto();
      window.removeEventListener("resize", onResizeCf);
      window.removeEventListener("keydown", onKey);
    };
  }

  /* ==================== MODULE 2: Archival Folder-Tab Deep Reasoning Reader ==================== */
  function mountDeepReasoningReader(c) {
    const mount = $("#deep-reason-mount");
    let activeTab = "visual";

    const techHeadings = [];
    for (const ln of (c.tech_detail_md || "").split("\n")) {
      const m = ln.match(/^###\s+(.+)$/);
      if (m) techHeadings.push(m[1].trim());
    }

    function enhanceFrameJumps(htmlStr) {
      // Handles BOTH single ("第 95 帧") AND multi-frame ("第 95、125 帧", "第 0、80、200 帧")!
      return htmlStr.replace(/第\s*(\d+(?:[、,，]\s*\d+)*)\s*帧/g, (_, listStr) => {
        const nums = listStr.split(/[、,，]\s*/).map((s) => s.trim()).filter(Boolean);
        return nums
          .map((num) => `<button class="inline-frame-jump" type="button" data-inline-frame="${num}" title="跳转到视频第 ${num} 帧">▶ 第 ${num} 帧</button>`)
          .join(" ");
      });
    }

    function renderBody() {
      const body = $("#dr-body", mount);
      if (activeTab === "visual") {
        body.innerHTML = `<div class="prose">${renderMarkdown(c.visual_guide_md)}</div>`;
      } else if (activeTab === "tech") {
        const toc = techHeadings.length
          ? `<div class="tech-toc">${techHeadings
              .map((h, i) => `<button class="tech-toc-pill" type="button" data-toc-idx="${i}">${esc(h.replace(/`/g, ""))}</button>`)
              .join("")}</div>`
          : "";
        body.innerHTML = `${toc}<div class="prose">${renderMarkdown(c.tech_detail_md, { addHeadingIds: true })}</div>`;
        $$("[data-toc-idx]", body).forEach((b) => {
          b.addEventListener("click", () => {
            const el = document.getElementById(`td-sec-${b.dataset.tocIdx}`);
            if (el) el.scrollIntoView({ behavior: "smooth", block: "center" });
          });
        });
      } else if (activeTab === "guide") {
        body.innerHTML = `
          <p style="font-size:14px;color:var(--ink-muted);margin-bottom:16px">
            对照原片与标定图逐帧检验模型推理依据。点击蓝色帧号按钮可直接跳转至下方视频工作台对应帧：
          </p>
          <div class="reading-guide-list">
            ${c.reading_guide
              .map(
                (item, i) => `
              <div class="rg-card">
                <span class="rg-num">0${i + 1}</span>
                <div class="rg-body">${enhanceFrameJumps(renderMarkdown(item))}</div>
              </div>`
              )
              .join("")}
          </div>`;
        $$("[data-inline-frame]", body).forEach((btn) => {
          btn.addEventListener("click", () => {
            const rawF = Number(btn.dataset.inlineFrame);
            const targetF = c.id === "09" ? Math.max(0, rawF - 1) : rawF;
            const sec = document.getElementById("sec-studio");
            if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
            if (STATE.seekVideoFn) STATE.seekVideoFn(targetF);
          });
        });
      }
    }

    mount.innerHTML = `
      <div class="folder-tab-bar">
        <button class="folder-tab active" data-dr-tab="visual" type="button">看图讲解 · 空间直觉</button>
        <button class="folder-tab" data-dr-tab="tech" type="button">技术详解 · 公式与参数</button>
        ${c.reading_guide.length ? `<button class="folder-tab" data-dr-tab="guide" type="button">标定过程读图指南 (${c.reading_guide.length})</button>` : ""}
      </div>
      <div class="deep-reason-body" id="dr-body"></div>
    `;

    $$("[data-dr-tab]", mount).forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTab = btn.dataset.drTab;
        $$("[data-dr-tab]", mount).forEach((b) => b.classList.toggle("active", b === btn));
        renderBody();
      });
    });

    renderBody();
  }

  /* ==================== MODULE 3: Visual Reasoning Step Player ==================== */
  function mountReasoningInspector(c) {
    const mount = $("#inspector-mount");
    const gallery = c.gallery || [];
    if (!gallery.length) {
      mount.innerHTML = `<div style="padding:24px;color:var(--ink-muted)">本案例无中间过程图。</div>`;
      return null;
    }

    const firstMilestoneIdx =
      c.curated_figs.length && c.curated_figs[0].gallery_index >= 0 ? c.curated_figs[0].gallery_index : 0;
    let curIdx = firstMilestoneIdx;
    let timer = null;

    mount.innerHTML = `
      <div class="studio-card-head">
        <div class="studio-card-title">
          <span class="amber-dot"></span>
          <span>按会话顺序回放模型查看的标定画面</span>
          <span class="step-counter-badge" id="insp-counter">Step ${curIdx + 1} / ${gallery.length}</span>
        </div>
        <div class="seg-tray">
          <button class="s-btn" id="insp-prev" type="button">← 上一步</button>
          <button class="s-btn" id="insp-play" type="button">▶ 自动回放</button>
          <button class="s-btn" id="insp-next" type="button">下一步 →</button>
          <button class="s-btn" id="insp-zoom" type="button">放大全屏 ↗</button>
        </div>
      </div>

      <div class="inspector-layout">
        <div class="inspector-stage">
          <div class="inspector-img-wrap" id="insp-stage-click" title="点击全屏放大查看">
            <img id="insp-main-img" alt="" />
          </div>
          <div class="inspector-caption-bar">
            <div class="inspector-caption-text" id="insp-caption"></div>
            <span class="mono" style="font-size:11.5px;color:var(--ink-muted)" id="insp-file-tag"></span>
          </div>
        </div>

        <aside class="inspector-sidebar">
          <div class="sidebar-label">关键推理里程碑 (${c.curated_figs.length})</div>
          <div class="milestone-list" id="insp-milestones">
            ${c.curated_figs
              .map(
                (f, i) => `
              <button class="milestone-item" type="button" data-ms-idx="${i}">
                <div class="milestone-item-top">
                  <b>${esc(f.label)}</b>
                  <span>${f.gallery_index >= 0 ? `第 ${f.gallery_index + 1} / ${gallery.length} 步` : "专项图"}</span>
                </div>
                <p>${esc(f.caption)}</p>
              </button>`
              )
              .join("")}
          </div>
        </aside>
      </div>

      <div class="filmstrip-wrap">
        <div class="filmstrip-scrubber">
          <span class="mono" style="font-size:11px;color:var(--ink-muted)">01</span>
          <input id="insp-range" type="range" min="0" max="${gallery.length - 1}" value="${curIdx}" />
          <span class="mono" style="font-size:11px;color:var(--ink-muted)">${String(gallery.length).padStart(2, "0")}</span>
        </div>
        <div class="filmstrip-thumbs" id="insp-thumbs">
          ${gallery
            .map(
              (g, i) => `
            <button class="film-thumb ${g.milestone_caption ? "is-milestone" : ""}" type="button" data-thumb-idx="${i}" title="${esc(g.milestone_caption || g.label)}">
              <img loading="lazy" src="${g.src}" alt="${esc(g.label)}" />
              <span>${g.id}</span>
            </button>`
            )
            .join("")}
        </div>
      </div>
    `;

    const imgEl = $("#insp-main-img", mount);
    const capEl = $("#insp-caption", mount);
    const fileTagEl = $("#insp-file-tag", mount);
    const counterEl = $("#insp-counter", mount);
    const rangeEl = $("#insp-range", mount);
    const playBtn = $("#insp-play", mount);
    const thumbs = $$(".film-thumb", mount);
    const msBtns = $$(".milestone-item", mount);

    function showIdx(i, customFig = null) {
      if (customFig) {
        imgEl.src = customFig.src;
        capEl.innerHTML = `<span class="milestone-badge">关键里程碑</span><span>${esc(customFig.label)} — ${esc(customFig.caption)}</span>`;
        fileTagEl.textContent = customFig.label;
        msBtns.forEach((b, bi) => b.classList.toggle("active", c.curated_figs[bi] === customFig));
        return;
      }
      curIdx = (i + gallery.length) % gallery.length;
      const g = gallery[curIdx];
      imgEl.src = g.src;
      counterEl.textContent = `Step ${curIdx + 1} / ${gallery.length}`;
      rangeEl.value = String(curIdx);
      fileTagEl.textContent = `${g.label} (${curIdx + 1}/${gallery.length})`;

      if (g.milestone_caption) {
        capEl.innerHTML = `<span class="milestone-badge">关键里程碑</span><span>${esc(g.milestone_label || g.label)} — ${esc(g.milestone_caption)}</span>`;
      } else {
        capEl.innerHTML = `<span class="step-counter-badge">${esc(g.label)}</span><span style="color:var(--ink-muted)">模型会话过程检查画面（黄点标记为关键里程碑）</span>`;
      }

      thumbs.forEach((t, ti) => t.classList.toggle("active", ti === curIdx));
      if (thumbs[curIdx]) thumbs[curIdx].scrollIntoView({ behavior: "smooth", inline: "nearest", block: "nearest" });
      msBtns.forEach((b, bi) => b.classList.toggle("active", c.curated_figs[bi].gallery_index === curIdx));
    }

    function stopAuto() {
      if (timer) {
        clearInterval(timer);
        timer = null;
        playBtn.classList.remove("active");
        playBtn.textContent = "▶ 自动回放";
      }
    }

    $("#insp-prev", mount).addEventListener("click", () => { stopAuto(); showIdx(curIdx - 1); });
    $("#insp-next", mount).addEventListener("click", () => { stopAuto(); showIdx(curIdx + 1); });
    playBtn.addEventListener("click", () => {
      if (timer) stopAuto();
      else {
        playBtn.classList.add("active");
        playBtn.textContent = "⏸ 暂停回放";
        timer = setInterval(() => showIdx(curIdx + 1), 1200);
      }
    });
    rangeEl.addEventListener("input", () => { stopAuto(); showIdx(Number(rangeEl.value)); });
    thumbs.forEach((t) => t.addEventListener("click", () => { stopAuto(); showIdx(Number(t.dataset.thumbIdx)); }));
    msBtns.forEach((b) =>
      b.addEventListener("click", () => {
        stopAuto();
        const f = c.curated_figs[Number(b.dataset.msIdx)];
        if (f.gallery_index >= 0) showIdx(f.gallery_index);
        else showIdx(curIdx, f);
      })
    );

    const openCurrentInLightbox = () => {
      const items = gallery.map((g) => ({
        src: g.src,
        caption: g.milestone_caption ? `${g.milestone_label || g.label} · ${g.milestone_caption}` : `${c.short_title} · ${g.label}`,
      }));
      openLightbox(items, curIdx);
    };
    $("#insp-stage-click", mount).addEventListener("click", openCurrentInLightbox);
    $("#insp-zoom", mount).addEventListener("click", openCurrentInLightbox);

    STATE.jumpInspectorFn = (idx) => { stopAuto(); showIdx(idx); };
    showIdx(curIdx);
    return stopAuto;
  }

  /* ==================== MODULE 4: Interactive Before / After Curtain Wipe & Case 10 3-Cam CoT Lab ==================== */
  function mountCase10CotLab(mount, c) {
    let activeTab = "calib";
    let showObs = true, showFit = true, showRef = true, showProj = true;
    let curFrame = 125;
    let timer = null;
    let destroyed = false;

    const isEn = I18N.isEn();
    const compareRows = [0, 40, 55, 64, 80, 94, 112, 125, 137, 145, 155, 175, 191, 209, 216, 238];
    const events = isEn
      ? [[0, "Rest"], [58, "Lift-off"], [125, "Occluded"], [129, "Shared"], [143, "Release"], [150, "Tilt Flip"], [210, "Placed"]]
      : [[0, "静置"], [58, "离桌"], [125, "夹指遮挡"], [129, "共持"], [143, "松开"], [150, "换向"], [210, "放下"]];

    const subImgs = c.submission_imgs || [];
    const subItems = subImgs.map((s) => ({ src: s.src, label: s.label, caption: s.caption }));

    mount.innerHTML = `
      <div class="studio-card-head">
        <div class="seg-tray" id="lab10-tabs">
          <button class="s-btn active" type="button" data-lab-tab="calib">${esc(t("lab_t1"))}</button>
          <button class="s-btn" type="button" data-lab-tab="seg">${esc(t("lab_t2"))}</button>
          <button class="s-btn" type="button" data-lab-tab="compare">${esc(t("lab_t3"))}</button>
          <button class="s-btn" type="button" data-lab-tab="proj">${esc(t("lab_t4"))}</button>
        </div>
        <span class="mono" style="font-size:11.5px;color:var(--ink-muted)">${isEn ? "252 frames · 24 fps · Live recomputation" : "252 帧 · 24 fps · 实录复算交互"}</span>
      </div>

      <div class="lab10-body" id="lab10-body">
        <div class="lab10-loading" id="lab10-loading">
          <div class="spinner" style="width:24px;height:24px;border-width:2px"></div>
          <span>${esc(t("lab_loading"))}</span>
        </div>

        <!-- TAB 1: 3-Camera Calibration -->
        <div class="lab10-pane" data-lab-pane="calib" hidden>
          <div class="lab10-toolbar">
            <div class="seg-tray">
              <button class="s-btn amber active" type="button" id="lab-tog-obs">${esc(t("lab_obs"))}</button>
              <button class="s-btn active" type="button" id="lab-tog-fit">${esc(t("lab_fit"))}</button>
              <button class="s-btn active" type="button" id="lab-tog-ref">${esc(t("lab_ref"))}</button>
            </div>
            <span class="mono lab10-meta">${isEn ? "f = 1,274 / 252 / 249 px · 670 mm baseline · 144/143/109/115 ray pts" : "焦距 ≈ 1,274 / 252 / 249 px · A–B 间距 670 mm · 144/143/109/115 候选点"}</span>
          </div>
          <div class="lab10-canvas-wrap">
            <canvas id="lab-c0" width="1120" height="666"></canvas>
          </div>
          <p class="lab10-note">${isEn
            ? "Top: Fixed camera frame 125 (both A & B circles uncovered). Bottom: Wrist 1 frame 0 (circle B) and Wrist 2 frame 78 (circle A). 144 outward rays per circle probe darkest rim pixels; toggling cyan model curves off isolates raw measured points."
            : "上方为固定镜头第 125 帧（碗已离桌，A、B 圆同时露出）；下方为 1 号腕第 0 帧与 2 号腕第 78 帧。沿每个圆发出 144 条短射线试探 31 个位置找暗边，关掉青色模型投影即可单看程序实测点。"
          }</p>
        </div>

        <!-- TAB 2: Color Mask & 180-Ray Rim Edge -->
        <div class="lab10-pane" data-lab-pane="seg" hidden>
          <div class="lab10-scrubber">
            <button class="s-btn" type="button" id="lab-play-1">${esc(t("lab_play"))}</button>
            <button class="s-btn" type="button" id="lab-minus">−1</button>
            <input type="range" id="lab-scr-1" min="0" max="251" value="125" aria-label="Frame" />
            <button class="s-btn" type="button" id="lab-plus">+1</button>
            <span class="mono lab10-counter" id="lab-counter-1">125 / 251</span>
          </div>
          <div class="lab10-events" id="lab-events-1">
            ${events.map(([fr, lbl]) => `<button class="kf-chip" type="button" data-lab-go="${fr}">${fr} · ${esc(lbl)}</button>`).join("")}
          </div>
          <div class="lab10-canvas-wrap">
            <canvas id="lab-c1" width="1320" height="388"></canvas>
          </div>
          <div class="lab10-readout mono" id="lab-measure"></div>
          <p class="lab10-note">${isEn
            ? "Center: pixels passing orange-bowl color filter inside a 127×99 crop (red dot = median centroid). Right: 180 normal rays search ±5.5 px across 3 iterations to weight bright-to-dark rim edges (yellow) and fit the cyan ellipse."
            : "中图为 127×99 局部窗口内通过橙色碗身阈值筛选的二值掩膜（红点为中位质心）；右图沿椭圆布置 180 个法线点迭代三轮寻找明暗边界（黄点越亮权重越高），拟合出青色碗沿椭圆。"
          }</p>
          <details class="points-fold" style="margin-top:10px">
            <summary>
              <span>${esc(t("lab_thresh_fold"))}</span>
              <span class="mono" style="font-size:11.5px;color:var(--cobalt)">${esc(t("gt_expand"))}</span>
            </summary>
            <div style="padding:12px 16px;font-size:13.5px;color:var(--ink-secondary);line-height:1.65">
              ${isEn
                ? "Crop window: 127×99 px around previous center. RGB (0–255) mask criteria: <code>R−G &gt; 40</code>, <code>G−B &gt; 9</code>, <code>R−G &gt; 0.35G</code>, <code>R &gt; 72</code>, <code>B &lt; 120</code>; per-axis displacement clamped to 9 px. Normal edge search starts at ±5.5 px (0.25 px step) and narrows over 3 rounds."
                : "每帧在上一帧中心周围截取 <code>127 × 99 px</code> 窗口，RGB（0–255）须同时满足 <code>R−G &gt; 40</code>、<code>G−B &gt; 9</code>、<code>R−G &gt; 0.35G</code>、<code>R &gt; 72</code>、<code>B &lt; 120</code>，中心每轴位移限幅 9 px；法线边缘首轮向两侧各搜 5.5 px（步长 0.25 px），后两轮逐步收窄。"
              }
            </div>
          </details>
        </div>

        <!-- TAB 3: Before vs After Depth Correction -->
        <div class="lab10-pane" data-lab-pane="compare" hidden>
          <div class="lab10-toolbar">
            <label class="lab10-select-wrap">
              <span>${esc(t("lab_frame_sel"))}</span>
              <select id="lab-cmp-sel" class="lab10-select">
                ${compareRows.map((r, i) => `<option value="${i}" ${r === 125 ? "selected" : ""}>${isEn ? `Frame ${r}` : `第 ${r} 帧`}</option>`).join("")}
              </select>
            </label>
            <button class="s-btn" type="button" id="lab-cmp-sync">${esc(t("lab_sync_seg"))}</button>
            <span class="mono lab10-meta">${isEn ? "Session Plates 21 (Before) vs 24 (After)" : "会话原图 21（修正前）vs 24（修正后）"}</span>
          </div>
          <div class="lab10-canvas-wrap">
            <canvas id="lab-c2" width="1152" height="552"></canvas>
          </div>
          <p class="lab10-note">${isEn
            ? "Look at frame 125 rightmost column (Wrist 2): before correction the green rim drops onto the lower orange body, even though the frontal view looks aligned. Because the bowl is ~90 px wide in the frontal view, 1 px of gripper-occluded narrowing shifts estimated depth by ~3 cm. Clear-frame diameter priors + wrist arc refinement pull the 3D rim right back onto the white edge."
            : "看第 125 帧最右列（2 号腕）：上排绿弧掉到了橙色碗身下方，而最左列正面几乎看不出异常——因为正面碗宽仅约 90 px，被夹指遮挡量窄 1 px 就会造成约 3 cm 深度漂移。借前后清楚帧约束直径并结合腕图露出的弧线修正后，下排绿弧精准回到白色碗沿。"
          }</p>
        </div>

        <!-- TAB 4: 3D Circle Reprojection onto 3 Live Videos -->
        <div class="lab10-pane" data-lab-pane="proj" hidden>
          <div class="lab10-scrubber">
            <button class="s-btn" type="button" id="lab-play-2">${esc(t("lab_play"))}</button>
            <input type="range" id="lab-scr-2" min="0" max="251" value="125" aria-label="Reprojection Frame" />
            <button class="s-btn active" type="button" id="lab-tog-proj">${esc(t("lab_proj"))}</button>
            <span class="mono lab10-counter" id="lab-counter-2">125 / 251</span>
          </div>
          <div class="lab10-events" id="lab-events-2">
            ${events.map(([fr, lbl]) => `<button class="kf-chip" type="button" data-lab-go="${fr}">${fr} · ${esc(lbl)}</button>`).join("")}
          </div>
          <div class="lab10-canvas-wrap">
            <canvas id="lab-c3" width="1544" height="578"></canvas>
          </div>
          <div class="lab10-readout mono" id="lab-readout"></div>
          <p class="lab10-note">${isEn
            ? "Origin at circle A center, +X toward B, +Z up. Solid green = near semicircle, dashed green = far semicircle projected simultaneously into HEAD, WRIST 1, and WRIST 2."
            : "以 A 圆心为原点、X 朝 B、Z 向上；绿实线绘制靠近相机的半圈，绿虚线绘制较远的半圈，实时同步回投固定全景与两路腕相机。"
          }</p>
          ${subImgs.length ? `
            <div class="lab10-submit-row">
              <span class="mono" style="font-size:11.5px;color:var(--ink-muted)">${esc(t("lab_submit_lbl"))}</span>
              <div class="lab10-submit-chips">
                ${subImgs.map((s, si) => `<button class="kf-chip" type="button" data-sub-lb="${si}">${esc(s.label)}</button>`).join("")}
              </div>
            </div>` : ""}
        </div>

        <video id="lab10-video" src="${c.videos[0]?.src || "assets/10/videos/observation.mp4"}" preload="auto" muted playsinline webkit-playsinline hidden></video>
      </div>
    `;

    $$("[data-sub-lb]", mount).forEach((btn) => {
      btn.addEventListener("click", () => openLightbox(subItems, Number(btn.dataset.subLb)));
    });

    const video = $("#lab10-video", mount);
    const bg = "#131c21", yellow = "#ffd24d", cyan = "#57ecff", pink = "#ff689b", green = "#43eb84";
    const drawLine = (a, pts, color, w = 1.4) => {
      a.beginPath();
      pts.forEach(([x, y], i) => (i === 0 ? a.moveTo(x, y) : a.lineTo(x, y)));
      a.strokeStyle = color;
      a.lineWidth = w;
      a.stroke();
    };
    const drawDot = (a, x, y, color, r) => {
      a.beginPath();
      a.arc(x, y, r, 0, Math.PI * 2);
      a.fillStyle = color;
      a.fill();
    };
    const drawText = (a, s, x, y, sz = 22, color = "#ffffff") => {
      a.fillStyle = color;
      a.font = `600 ${sz}px -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif`;
      a.fillText(s, x, y);
    };
    const clearCtx = (a) => {
      a.fillStyle = bg;
      a.fillRect(0, 0, a.canvas.width, a.canvas.height);
    };

    let lab = null, deskImgs = [], checkImgs = [];

    function drawCalibration() {
      if (!lab || !deskImgs.length) return;
      const a = $("#lab-c0", mount).getContext("2d");
      clearCtx(a);
      const panels = [
        [0, 0, 0, 302, 0, 50, 1024, 182, 1120 / 1024, isEn ? "Fixed Camera · f125   Left A / Right B" : "固定镜头  ·  第 125 帧　　左 A　/　右 B"],
        [2, 1, 1032, 165, 0, 499, 512, 123, 552 / 512, isEn ? "Wrist 1 · f0   Viewing Circle B" : "1 号腕  ·  第 0 帧　看 B 圆"],
        [3, 2, 1032, 455, 568, 499, 512, 123, 552 / 512, isEn ? "Wrist 2 · f78   Viewing Circle A" : "2 号腕  ·  第 78 帧　看 A 圆"],
        [0, 0, 226, 375, 0, 267, 568, 96, 1120 / 568, ""],
      ];
      for (const [k, im, sx, sy, x, y, w, h, z, title] of panels) {
        a.save();
        if (title) drawText(a, title, x + 12, y - 15);
        a.translate(x, y);
        a.scale(z, z);
        a.beginPath();
        a.rect(0, 0, w, h);
        a.clip();
        a.drawImage(deskImgs[im], sx, sy, w, h, 0, 0, w, h);
        a.translate(k === 0 ? -sx : 0, k === 0 ? -sy : -165);
        for (const idx of k === 0 ? [0, 1] : [k]) {
          const M = lab.C.views[idx], obs = lab.C.obs;
          if (showFit) {
            drawLine(a, M.ring, cyan, 1.25 / z);
            drawLine(a, [0, 1, 3, 2, 0].map((j) => M.table[j]), cyan, 1.3 / z);
            drawLine(a, M.lbl, cyan, 1.5 / z);
          }
          if (showObs) for (const pt of obs.rings[idx]) drawDot(a, pt[0], pt[1], yellow, 1.25 / z);
          if (showRef) {
            const refPts = [...obs.labels[idx], ...(k === 0 ? obs.headcorner : [obs.wristcorner[k - 2]])];
            for (const pt of refPts) drawDot(a, pt[0], pt[1], pink, 3.3 / z);
          }
        }
        a.restore();
      }
    }

    function drawCompare() {
      if (!lab || !checkImgs.length) return;
      const a = $("#lab-c2", mount).getContext("2d");
      const n = Number($("#lab-cmp-sel", mount).value);
      clearCtx(a);
      for (let j = 0; j < 2; j++) {
        a.drawImage(checkImgs[j], 0, n * 144, 768, 144, 0, j * 276 + 50, 1152, 216);
        const hdr = isEn
          ? `Frame ${compareRows[n]}  ${j ? "After Fix" : "Before Fix"}  ·  Fixed`
          : `第 ${compareRows[n]} 帧　${j ? "修正后" : "修正前"}　·　固定镜头`;
        drawText(a, hdr, 17, j * 276 + 34, 22, j ? cyan : yellow);
        drawText(a, isEn ? "Wrist 1" : "1 号腕", 404, j * 276 + 34, 22);
        drawText(a, isEn ? "Wrist 2" : "2 号腕", 789, j * 276 + 34, 22);
      }
    }

    const maskCanvas = document.createElement("canvas");
    maskCanvas.width = 127;
    maskCanvas.height = 99;
    const maskCtx = maskCanvas.getContext("2d");

    function drawVideoFrames() {
      if (!lab || destroyed || video.readyState < 2 || video.seeking) return;
      const f = curFrame;
      // 1. Segmentation & 180-ray ellipse canvas
      const a = $("#lab-c1", mount).getContext("2d");
      const [x0, y0, m, xc, yc] = lab.S.masks[f];
      const bin = atob(m);
      const { ell, edge } = lab.S.frames[f];
      const [ex, ey, rx, ry, tilt] = ell;
      clearCtx(a);
      const labels = isEn
        ? [`01  Raw Crop · f${f}`, "02  Color-Filtered Mask", "03  180-Ray Edges & Ellipse"]
        : [`01　原视频局部 · 第 ${f} 帧`, "02　按颜色留下的像素", "03　取边缘点，拟合椭圆"];
      for (let j = 0; j < 3; j++) {
        const off = j * 443;
        drawText(a, labels[j], off + 12, 33, 21);
        a.save();
        a.translate(off, 49);
        a.scale(3.4, 3.4);
        a.beginPath();
        a.rect(0, 0, 127, 99);
        a.clip();
        a.translate(-x0, -y0);
        if (j !== 1) {
          a.drawImage(video, 0, 0);
        } else {
          maskCtx.fillStyle = "#000000";
          maskCtx.fillRect(0, 0, 127, 99);
          maskCtx.fillStyle = "#ffffff";
          for (let k = 0; k < 127 * 99; k++) {
            if ((bin.charCodeAt(k >> 3) >> (7 - (k & 7))) & 1) maskCtx.fillRect(k % 127, Math.floor(k / 127), 1, 1);
          }
          a.imageSmoothingEnabled = false;
          a.drawImage(maskCanvas, x0, y0);
          drawDot(a, xc, yc, "#f15a33", 1.6);
        }
        if (j === 2) {
          for (const [u, w, r] of edge) {
            a.globalAlpha = 0.14 + 0.86 * r;
            drawDot(a, u, w, yellow, 0.55);
          }
          a.globalAlpha = 1;
          const pts = [];
          for (let k = 0; k <= 200; k++) {
            const ang = (k * Math.PI) / 100;
            pts.push([ex + rx * Math.cos(ang), ey + ry * Math.sin(ang) + tilt * rx * Math.cos(ang)]);
          }
          drawLine(a, pts, cyan, 0.48);
        }
        a.restore();
      }
      $("#lab-measure", mount).textContent = isEn
        ? `f${f} · Mask centroid (${xc}, ${yc}) · Fitted cyan ellipse center (${ex.toFixed(1)}, ${ey.toFixed(1)}), horizontal width ${(2 * rx).toFixed(1)} px`
        : `第 ${f} 帧　红点中位质心 (${xc}, ${yc}) · 青色椭圆中心 (${ex.toFixed(1)}, ${ey.toFixed(1)}) · 水平宽度 ${(2 * rx).toFixed(1)} px`;

      // 2. 3-Camera 3D rim reprojection canvas
      const g = $("#lab-c3", mount).getContext("2d");
      g.drawImage(video, 0, 0);
      if (showProj) {
        const viewRects = [[0, 0, 1024, 578], [1032, 0, 512, 288], [1032, 290, 512, 288]];
        viewRects.forEach(([u, w, width, h], j) => {
          g.save();
          g.translate(u, w);
          g.beginPath();
          g.rect(0, 0, width, h);
          g.clip();
          const path = lab.P[f][j];
          for (let i = 0; i < path.length - 1; i++) {
            const p = path[i], q = path[i + 1];
            if (p && q && (p[2] || i % 4 < 2)) drawLine(g, [p, q], green, 2.2);
          }
          g.restore();
        });
      }
      const [xx, yy, zz, beta] = lab.T[f];
      const tiltNote = Math.abs(beta) < 0.1
        ? (isEn ? "near level" : "接近水平")
        : beta > 0 ? (isEn ? "B-side lower" : "B 侧低") : (isEn ? "A-side lower" : "A 侧低");
      $("#lab-readout", mount).textContent = isEn
        ? `f${f} · Bowl Rim Center (${xx}, ${yy}, ${zz}) mm · Signed Tilt β = ${beta}° (${tiltNote})`
        : `第 ${f} 帧　碗口圆心 (${xx}, ${yy}, ${zz}) mm · 有符号倾角 β = ${beta}°（${tiltNote}）`;
      $("#lab-counter-1", mount).textContent = `${f} / 251`;
      $("#lab-counter-2", mount).textContent = `${f} / 251`;
    }

    function stopPlay() {
      if (timer) { clearInterval(timer); timer = null; }
      const p1 = $("#lab-play-1", mount), p2 = $("#lab-play-2", mount);
      if (p1) p1.textContent = t("lab_play");
      if (p2) p2.textContent = t("lab_play");
    }

    function seekFrame(n) {
      curFrame = Math.min(251, Math.max(0, n));
      const s1 = $("#lab-scr-1", mount), s2 = $("#lab-scr-2", mount);
      if (s1) s1.value = String(curFrame);
      if (s2) s2.value = String(curFrame);
      $$("[data-lab-go]", mount).forEach((b) => b.classList.toggle("active", Number(b.dataset.labGo) === curFrame));
      if (video.readyState >= 1) {
        video.currentTime = (curFrame + 0.25) / 24;
      }
    }

    function goFrame(n) { stopPlay(); seekFrame(n); }

    function showTab(tabId) {
      activeTab = tabId;
      if (tabId !== "seg" && tabId !== "proj") stopPlay();
      $$("[data-lab-tab]", mount).forEach((b) => b.classList.toggle("active", b.dataset.labTab === tabId));
      $$("[data-lab-pane]", mount).forEach((p) => { p.hidden = p.dataset.labPane !== tabId; });
      if (!lab) return;
      if (tabId === "calib") drawCalibration();
      else if (tabId === "compare") drawCompare();
      else if (tabId === "seg" || tabId === "proj") {
        if (video.readyState >= 2) drawVideoFrames();
        else seekFrame(curFrame);
      }
    }

    $$("[data-lab-tab]", mount).forEach((b) => b.addEventListener("click", () => showTab(b.dataset.labTab)));
    $("#lab-tog-obs", mount).addEventListener("click", (e) => { showObs = !showObs; e.currentTarget.classList.toggle("active", showObs); drawCalibration(); });
    $("#lab-tog-fit", mount).addEventListener("click", (e) => { showFit = !showFit; e.currentTarget.classList.toggle("active", showFit); drawCalibration(); });
    $("#lab-tog-ref", mount).addEventListener("click", (e) => { showRef = !showRef; e.currentTarget.classList.toggle("active", showRef); drawCalibration(); });
    $("#lab-tog-proj", mount).addEventListener("click", (e) => { showProj = !showProj; e.currentTarget.classList.toggle("active", showProj); drawVideoFrames(); });

    const togglePlay = () => {
      if (timer) return stopPlay();
      $("#lab-play-1", mount).textContent = t("lab_pause");
      $("#lab-play-2", mount).textContent = t("lab_pause");
      timer = setInterval(() => { if (!video.seeking) seekFrame((curFrame + 1) % 252); }, 185);
    };
    $("#lab-play-1", mount).addEventListener("click", togglePlay);
    $("#lab-play-2", mount).addEventListener("click", togglePlay);
    $("#lab-minus", mount).addEventListener("click", () => goFrame(curFrame - 1));
    $("#lab-plus", mount).addEventListener("click", () => goFrame(curFrame + 1));
    $("#lab-scr-1", mount).addEventListener("input", (e) => goFrame(Number(e.target.value)));
    $("#lab-scr-2", mount).addEventListener("input", (e) => goFrame(Number(e.target.value)));
    $$("[data-lab-go]", mount).forEach((b) => b.addEventListener("click", () => goFrame(Number(b.dataset.labGo))));
    $("#lab-cmp-sel", mount).addEventListener("change", drawCompare);
    $("#lab-cmp-sync", mount).addEventListener("click", () => {
      const targetF = compareRows[Number($("#lab-cmp-sel", mount).value)];
      showTab("seg");
      goFrame(targetF);
    });

    video.addEventListener("loadedmetadata", () => seekFrame(curFrame));
    video.addEventListener("loadeddata", drawVideoFrames);
    video.addEventListener("seeked", drawVideoFrames);

    const loadImg = (src) => new Promise((resolve) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = () => resolve(im);
      im.src = src;
    });

    loadJsonCached(c.cot_lab_url, STATE.labCache).then(async (data) => {
      if (destroyed) return;
      lab = data;
      const [dImgs, cImgs] = await Promise.all([
        Promise.all(lab.desk.map(loadImg)),
        Promise.all(lab.checks.map(loadImg)),
      ]);
      if (destroyed) return;
      deskImgs = dImgs;
      checkImgs = cImgs;
      const loader = $("#lab10-loading", mount);
      if (loader) loader.hidden = true;
      showTab(activeTab);
      if (video.readyState >= 1) seekFrame(curFrame);
    });

    return () => {
      destroyed = true;
      stopPlay();
      video.pause();
    };
  }

  function mountCase11RimLab(mount, c) {
    const isEn = I18N.isEn();
    let f = 66, iterIdx = 0, step = 2, timer = null, destroyed = false, lab = null;
    const yel = "#ffdf55", cyan = "#45fff2", pink = "#ff73b6";
    const phases = isEn
      ? [
          ["Raw Crop", "Locate the bright bowl rim", "Notice the sharp transition between pale interior and orange outer wall; by f143 grippers occlude both ends, leaving only partial arcs."],
          ["120-Ray Search", "Probe normal edges outward & inward", "120 sample points along the predicted contour search perpendicular to the rim; white ticks show every 5th ray, yellow dots show weighted edge hits."],
          ["Ellipse Fit", "Converge over 5 weighted iterations", "Switch rounds 1–5 to watch the dashed prior ellipse pull onto the solid cyan refined contour."],
          ["3D Rim + Stripe", "Constrain tilt with two parallel circles", "Projects both the bowl rim (cyan) and lower ceramic stripe (pink) together to disambiguate pitch & depth."],
          ["Final 3D Center", "Verify final 3D rim center in fixed view", "Yellow cross marks the final wrist-refined 3D bowl rim center projected back into the panoramic frame."],
        ]
      : [
          ["原帧", "先找浅色碗沿", "看碗口靠近镜头一侧：内浅外橙，边界跳变清晰；到第 143 帧夹指挡住两端，只能靠剩余弧线判断整圈。"],
          ["沿边搜索", "沿 120 条法线向两侧找边", "沿起始轮廓布 120 个点垂直法线搜索（每 5 点画一条白线），黄点为选中的候选边缘。"],
          ["调整椭圆", "5 轮迭代贴住可信边缘", "切换第 1–5 轮，观察白虚线（调整前）如何逐步拉齐到青实线（调整后）。"],
          ["三维回投", "用碗口 + 碗身环带双平行圆定倾角", "把碗口（青线）与下方浅色环带（粉线）作为双平行圆同时投回画面，增加倾角约束。"],
          ["最终圆心", "在固定画面核验最终三维圆心", "黄十字标出融合腕视角修正后的最终三维碗口圆心在固定镜头中的投影位置。"],
        ];
    const jumps = isEn
      ? [[0, "Table"], [47, "Lift"], [66, "Rising"], [116, "Reach"], [143, "Shared"], [155, "Release"], [200, "Flipped"], [218, "Placed"], [251, "Rest"]]
      : [[0, "桌上"], [47, "离桌"], [66, "上升"], [116, "递出"], [143, "共持"], [155, "松爪"], [200, "换向后"], [218, "落桌"], [251, "静止"]];

    mount.innerHTML = `
      <div class="studio-card-head">
        <div class="seg-tray" id="lab11-phases">
          ${phases.map((p, k) => `<button class="s-btn ${k === step ? "active" : ""}" type="button" data-p11="${k}">${k + 1} · ${esc(p[0])}</button>`).join("")}
        </div>
        <div class="seg-tray" id="lab11-iters">
          ${[0, 1, 2, 3, 4].map((k) => `<button class="s-btn ${k === 0 ? "active" : ""}" type="button" data-i11="${k}">${isEn ? `Iter ${k + 1}` : `第 ${k + 1} 轮`}</button>`).join("")}
        </div>
      </div>
      <div class="lab10-body">
        <div class="lab10-loading" id="lab11-loading">
          <div class="spinner" style="width:24px;height:24px;border-width:2px"></div>
          <span>${esc(t("lab_loading"))}</span>
        </div>
        <div id="lab11-stage" hidden>
          <div class="lab10-scrubber">
            <button class="s-btn" type="button" id="lab11-play">${esc(t("lab_play"))}</button>
            <button class="s-btn" type="button" id="lab11-back">−1</button>
            <input type="range" id="lab11-scr" min="0" max="251" value="66" aria-label="Rim Frame" />
            <button class="s-btn" type="button" id="lab11-fwd">+1</button>
            <span class="mono lab10-counter" id="lab11-cnt">66 / 251</span>
          </div>
          <div class="lab10-events">
            ${jumps.map(([fr, lbl]) => `<button class="kf-chip ${fr === 66 ? "active" : ""}" type="button" data-j11="${fr}">${fr} · ${esc(lbl)}</button>`).join("")}
          </div>
          <div class="lab11-grid">
            <div class="lab10-canvas-wrap">
              <canvas id="lab11-detail" width="1120" height="504"></canvas>
            </div>
            <div class="lab11-side">
              <div class="lab10-canvas-wrap">
                <canvas id="lab11-ctx" width="1024" height="578"></canvas>
              </div>
              <div class="lab11-spark-wrap">
                <span class="mono" style="font-size:11px;color:var(--ink-muted)">${isEn ? "Bowl Rim Height Z (mm)" : "碗口高度 Z 曲线（mm）"}</span>
                <canvas id="lab11-graph" width="720" height="190"></canvas>
              </div>
            </div>
          </div>
          <div class="lab10-readout mono" id="lab11-read"></div>
          <p class="lab10-note" id="lab11-desc"></p>
        </div>
        <video id="lab11-vid" src="${c.videos[0]?.src || "assets/11/videos/observation.mp4"}" preload="auto" muted playsinline webkit-playsinline hidden></video>
      </div>
    `;

    const v = $("#lab11-vid", mount);
    const a = $("#lab11-detail", mount).getContext("2d");
    const ctx = $("#lab11-ctx", mount).getContext("2d");
    const g = $("#lab11-graph", mount).getContext("2d");
    const ang = Array.from({ length: 120 }, (_, i) => (i * Math.PI) / 60);
    const xy = (p, th) => [p[0] + p[2] * Math.cos(th), p[1] + p[3] * Math.sin(th) + p[4] * p[2] * Math.cos(th)];
    const dLine = (pts, color, width = 0.29, dash = []) => {
      a.beginPath();
      a.setLineDash(dash);
      pts.forEach(([x, y], idx) => (idx === 0 ? a.moveTo(x, y) : a.lineTo(x, y)));
      a.strokeStyle = color;
      a.lineWidth = width;
      a.stroke();
      a.setLineDash([]);
    };
    const dRing = (p, color, dash = []) => dLine([...ang, 0].map((th) => xy(p, th)), color, 0.31, dash);

    function draw() {
      if (!lab || destroyed || v.readyState < 2 || v.seeking) return;
      const [p, q, d, w] = lab.D.steps[5 * f + iterIdx];
      const [xc, yc] = lab.V.centers[f];
      const x0 = Math.round(xc) - 80, y0 = Math.round(yc) - 36;

      ctx.drawImage(v, 0, 0, 1024, 578, 0, 0, 1024, 578);
      ctx.strokeStyle = cyan;
      ctx.lineWidth = 4;
      ctx.strokeRect(x0, y0, 160, 72);

      a.setTransform(7, 0, 0, 7, -x0 * 7, -y0 * 7);
      a.drawImage(v, 0, 0);
      if (step === 1 || step === 2) {
        if (step === 1) dRing(p, cyan);
        else dRing(p, "#ffffff", [1, 0.8]);
        ang.forEach((th, k) => {
          const [x, y] = xy(p, th);
          const u = Math.cos(th) / p[2] - (p[4] * Math.sin(th)) / p[3];
          const h = Math.sin(th) / p[3];
          const r = Math.hypot(u, h);
          const m = iterIdx ? 4 : 9;
          const pos = (l) => [x + (l * u) / r, y + (l * h) / r];
          if (step === 1 && k % 5 === 0) dLine([pos(-m), pos(m)], "#ffffffbe", 0.18);
          a.globalAlpha = 0.05 + (0.95 * w[k]) / 100;
          a.fillStyle = yel;
          const [px, py] = pos(d[k]);
          a.beginPath();
          a.arc(px, py, 0.37, 0, Math.PI * 2);
          a.fill();
          a.globalAlpha = 1;
        });
        if (step === 2) dRing(q, cyan);
      } else if (step === 3) {
        dLine(lab.V.lines[f][0], cyan, 0.41);
        dLine(lab.V.lines[f][1], pink, 0.45);
      } else if (step === 4) {
        dLine([[xc - 4, yc], [xc + 4, yc]], yel, 0.45);
        dLine([[xc, yc - 4], [xc, yc + 4]], yel, 0.45);
      }
      a.setTransform(1, 0, 0, 1, 0, 0);

      $("#lab11-iters", mount).style.display = step === 1 || step === 2 ? "inline-flex" : "none";
      $$("[data-p11]", mount).forEach((b) => b.classList.toggle("active", Number(b.dataset.p11) === step));
      $$("[data-i11]", mount).forEach((b) => b.classList.toggle("active", Number(b.dataset.i11) === iterIdx));
      $("#lab11-desc", mount).innerHTML = `<strong>${esc(phases[step][1])}</strong> — ${esc(phases[step][2])}`;
      $("#lab11-cnt", mount).textContent = `${f} / 251`;
      $("#lab11-read", mount).textContent =
        step === 1 || step === 2
          ? (isEn ? `f${f} · After Iter ${iterIdx + 1}: ellipse center (${q[0].toFixed(2)}, ${q[1].toFixed(2)}) px` : `第 ${f} 帧 · 第 ${iterIdx + 1} 轮后椭圆中心 (${q[0].toFixed(2)}, ${q[1].toFixed(2)}) px`)
          : step === 3
          ? (isEn ? `f${f} · Fixed-camera rim diameter ≈ 193.5 mm · Dual parallel circles (rim + stripe)` : `第 ${f} 帧 · 固定机位估计碗口直径约 193.5 mm · 碗口与下方环带双平行圆约束`)
          : (isEn ? `f${f} · Final 3D rim center (${lab.D.traj[f].map((v) => v.toFixed(1)).join(", ")}) mm` : `第 ${f} 帧 · 最终三维碗口圆心 (${lab.D.traj[f].map((v) => v.toFixed(1)).join(", ")}) mm`);

      // Draw Z height sparkline
      g.clearRect(0, 0, 720, 190);
      const posG = (k) => [64 + k * 2.5, 168 - lab.D.traj[k][2] * 0.4];
      g.font = "20px ui-monospace, SFMono-Regular, monospace";
      g.fillStyle = "#8a94a0";
      for (const z of [0, 150, 300]) {
        const y = 168 - z * 0.4;
        g.fillText(String(z), 10, y + 6);
        g.fillRect(58, y, 640, 1);
      }
      g.beginPath();
      lab.D.traj.forEach((_, k) => {
        const [gx, gy] = posG(k);
        if (k === 0) g.moveTo(gx, gy);
        else g.lineTo(gx, gy);
      });
      g.strokeStyle = "#0071e3";
      g.lineWidth = 4;
      g.stroke();
      const [cx, cy] = posG(f);
      g.fillStyle = "#ef712d";
      g.beginPath();
      g.arc(cx, cy, 8, 0, Math.PI * 2);
      g.fill();
    }

    function stop() {
      if (timer) { clearInterval(timer); timer = null; }
      const pb = $("#lab11-play", mount);
      if (pb) pb.textContent = t("lab_play");
    }
    function seek(n) {
      f = Math.max(0, Math.min(251, n));
      $("#lab11-scr", mount).value = String(f);
      $$("[data-j11]", mount).forEach((b) => b.classList.toggle("active", Number(b.dataset.j11) === f));
      if (v.readyState >= 1) v.currentTime = (f + 0.25) / 24;
    }

    $$("[data-p11]", mount).forEach((b) => b.addEventListener("click", () => { step = Number(b.dataset.p11); draw(); }));
    $$("[data-i11]", mount).forEach((b) => b.addEventListener("click", () => { iterIdx = Number(b.dataset.i11); draw(); }));
    $$("[data-j11]", mount).forEach((b) => b.addEventListener("click", () => { stop(); seek(Number(b.dataset.j11)); }));
    $("#lab11-scr", mount).addEventListener("input", (e) => { stop(); seek(Number(e.target.value)); });
    $("#lab11-back", mount).addEventListener("click", () => { stop(); seek(f - 1); });
    $("#lab11-fwd", mount).addEventListener("click", () => { stop(); seek(f + 1); });
    $("#lab11-play", mount).addEventListener("click", () => {
      if (timer) return stop();
      $("#lab11-play", mount).textContent = t("lab_pause");
      timer = setInterval(() => { if (!v.seeking) seek((f + 1) % 252); }, 185);
    });
    v.addEventListener("loadedmetadata", () => seek(f));
    v.addEventListener("loadeddata", draw);
    v.addEventListener("seeked", draw);

    loadJsonCached(c.rim_lab_url, STATE.labCache).then((data) => {
      if (destroyed) return;
      lab = data;
      const ld = $("#lab11-loading", mount);
      if (ld) ld.hidden = true;
      const st = $("#lab11-stage", mount);
      if (st) st.hidden = false;
      if (v.readyState >= 1) seek(f);
      else draw();
    });

    return () => { destroyed = true; stop(); v.pause(); };
  }

  function mountCase12Compare(mount, c) {
    const isEn = I18N.isEn();
    const cmp = c.two_version_compare;
    const pairs = cmp.pairs || [];
    let cur = 0;
    mount.innerHTML = `
      <div class="studio-card-head">
        <div class="seg-tray" id="cmp12-tabs">
          ${pairs.map((p, i) => `<button class="s-btn ${i === 0 ? "active" : ""}" type="button" data-cmp12="${i}">${esc(isEn ? p.label_en : p.label_zh)}</button>`).join("")}
        </div>
        <span class="mono" style="font-size:11.5px;color:var(--ink-muted)">${esc(t("plates_hint"))}</span>
      </div>
      <div class="lab10-body">
        <div class="cmp12-grid" id="cmp12-grid"></div>
        <div class="table-scroll-wrap" style="margin-top:16px">
          <table class="gt-table num">
            <thead>
              <tr>
                <th>${isEn ? "Metric / Parameter" : "对照项"}</th>
                <th>${isEn ? "Earlier Solution" : "已有解答"}</th>
                <th>${isEn ? "Re-Calibrated Review" : "复核版（主答）"}</th>
              </tr>
            </thead>
            <tbody>
              ${(cmp.table || []).map(([k, v1, v2]) => `<tr><td>${esc(k)}</td><td>${esc(v1)}</td><td class="gt-cell-good">${esc(v2)}</td></tr>`).join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;
    const grid = $("#cmp12-grid", mount);
    function renderPair(i) {
      cur = i;
      const p = pairs[i];
      if (!p) return;
      $$("[data-cmp12]", mount).forEach((b) => b.classList.toggle("active", Number(b.dataset.cmp12) === i));
      const lbItems = [
        { src: p.orig_src, label: isEn ? "Earlier Solution" : "已有解答", caption: isEn ? `Earlier solution (${p.label_en}) · Elbow 71.6 px / 170.2 mm` : `已有解答（${p.label_zh}）· 肘点移动 71.6 px / 170.2 mm` },
        { src: p.rev_src, label: isEn ? "Reviewed Solution" : "复核版", caption: isEn ? `Re-calibrated review (${p.label_en}) · Elbow 70.2 px / 166.9 mm` : `复核版（${p.label_zh}）· 肘点移动 70.2 px / 166.9 mm` },
      ];
      grid.innerHTML = `
        <figure class="plate-card" data-cmp-lb="0">
          <div class="plate-img-wrap"><img loading="lazy" decoding="async" src="${p.orig_md || p.orig_src}" alt="Earlier" /></div>
          <figcaption><strong>${isEn ? "Earlier Solution" : "原题目录已有解答"}</strong><span>${isEn ? "Elbow 71.6 px · 170.2 mm · Tip 0.9 mm" : "肘点移动 71.6 px · 估计三维位移 170.2 mm"}</span></figcaption>
        </figure>
        <figure class="plate-card" data-cmp-lb="1">
          <div class="plate-img-wrap"><img loading="lazy" decoding="async" src="${p.rev_md || p.rev_src}" alt="Reviewed" /></div>
          <figcaption><strong>${isEn ? "Re-Calibrated Review (Primary)" : "原会话复核版（主答）"}</strong><span>${isEn ? "Elbow 70.2 px · 166.9 mm · Tip 1.0 mm" : "肘点移动 70.2 px · 估计三维位移 166.9 mm"}</span></figcaption>
        </figure>
      `;
      $$("[data-cmp-lb]", grid).forEach((el) => el.addEventListener("click", () => openLightbox(lbItems, Number(el.dataset.cmpLb))));
    }
    $$("[data-cmp12]", mount).forEach((b) => b.addEventListener("click", () => renderPair(Number(b.dataset.cmp12))));
    renderPair(0);
    return null;
  }

  function mountReprojLab(c, pointsData) {
    const mount = $("#reproj-mount");

    if (c.has_cot_lab && c.cot_lab_url) {
      return mountCase10CotLab(mount, c);
    }
    if (c.has_rim_lab && c.rim_lab_url) {
      return mountCase11RimLab(mount, c);
    }
    if (c.two_version_compare && (c.two_version_compare.pairs || []).length) {
      return mountCase12Compare(mount, c);
    }

    if (c.overlay_type === "svg" && c.svg_overlays.length) {
      let activeIdx = 0, showObs = true, showPred = true, wipePct = 50, wipeZoom = 1, filterToFrame = true;

      mount.innerHTML = `
        <div class="studio-card-head">
          <div class="seg-tray" id="svg-frame-pills">
            ${c.svg_overlays
              .map((ov, i) => `<button class="s-btn ${i === 0 ? "active" : ""}" type="button" data-svg-idx="${i}">${esc(ov.label)}</button>`)
              .join("")}
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center">
            <div class="seg-tray">
              <button class="s-btn" data-wipe="0" type="button">${esc(t("wipe_all"))}</button>
              <button class="s-btn active" data-wipe="50" type="button">${esc(t("wipe_half"))}</button>
              <button class="s-btn" data-wipe="100" type="button">${esc(t("wipe_raw"))}</button>
            </div>
            <div class="seg-tray">
              <button class="s-btn active" data-wzoom="1" type="button">1×</button>
              <button class="s-btn" data-wzoom="1.5" type="button">1.5×</button>
              <button class="s-btn" data-wzoom="2" type="button">2×</button>
            </div>
            <button class="s-btn amber active" id="tog-obs" type="button">${esc(t("wipe_obs"))}</button>
            <button class="s-btn active" id="tog-pred" type="button">${esc(t("wipe_pred"))}</button>
            <a class="s-btn" id="svg-raw-link" href="${c.svg_overlays[0].src}" target="_blank" rel="noopener">${esc(t("wipe_new_win"))}</a>
          </div>
        </div>
        <div class="wipe-stage" id="wipe-stage">
          <div class="wipe-zoom-wrap" id="wipe-zoom-wrap">
            <div class="wipe-box" id="wipe-box">
              <div class="wipe-layer raw-base" id="wipe-raw"></div>
              <div class="wipe-layer overlay-top" id="wipe-top"></div>
              <span class="wipe-tag left">${esc(t("wipe_tag_left"))}</span>
              <span class="wipe-tag right">${esc(t("wipe_tag_right"))}</span>
              <div class="wipe-divider" id="wipe-divider" style="left:50%">
                <div class="wipe-handle">⇄</div>
                <span class="wipe-pct-pill" id="wipe-pct-pill">50%</span>
              </div>
            </div>
          </div>
        </div>
        ${pointsData && pointsData.length ? `<div id="points-drawer"></div>` : ""}
      `;

      const wipeBox = $("#wipe-box", mount);
      const wipeZoomWrap = $("#wipe-zoom-wrap", mount);
      const wipeRaw = $("#wipe-raw", mount);
      const wipeTop = $("#wipe-top", mount);
      const wipeDiv = $("#wipe-divider", mount);
      const wipePctPill = $("#wipe-pct-pill", mount);
      const rawLink = $("#svg-raw-link", mount);

      function setWipe(pct, smooth = false) {
        wipePct = Math.max(0, Math.min(100, pct));
        wipeBox.classList.toggle("is-gliding", smooth);
        wipeTop.style.clipPath = `inset(0 0 0 ${wipePct}%)`;
        wipeDiv.style.left = `${wipePct}%`;
        if (wipePctPill) wipePctPill.textContent = `${Math.round(wipePct)}%`;
        $$("[data-wipe]", mount).forEach((b) => b.classList.toggle("active", Math.abs(Number(b.dataset.wipe) - wipePct) < 2));
      }

      function applyWipeZoom(z) {
        wipeZoom = z;
        wipeZoomWrap.style.transform = z === 1 ? "" : `scale(${z})`;
        $("#wipe-stage", mount).classList.toggle("is-zoomed", z > 1);
        $$("[data-wzoom]", mount).forEach((b) => b.classList.toggle("active", Number(b.dataset.wzoom) === z));
      }

      function applyLayers() {
        wipeTop.classList.toggle("hide-obs", !showObs);
        wipeTop.classList.toggle("hide-pred", !showPred);
        $("#tog-obs", mount).classList.toggle("active", showObs);
        $("#tog-pred", mount).classList.toggle("active", showPred);
      }

      async function loadOverlay(i) {
        activeIdx = i;
        const ov = c.svg_overlays[i];
        $$("#svg-frame-pills .s-btn", mount).forEach((b, bi) => b.classList.toggle("active", bi === i));
        rawLink.href = ov.src;
        let svgTxt = STATE.svgCache[ov.src];
        if (!svgTxt) {
          const res = await fetch(ov.src);
          svgTxt = await res.text();
          STATE.svgCache[ov.src] = svgTxt;
        }
        wipeRaw.innerHTML = svgTxt;
        wipeTop.innerHTML = svgTxt;
        applyLayers();
        setWipe(wipePct, false);
        renderPointsTable(ov);
      }

      // Drag anywhere on the image box to sweep the wipe curtain
      let draggingWipe = false;
      const updateFromClientX = (clientX) => {
        const rect = wipeBox.getBoundingClientRect();
        if (rect.width <= 0) return;
        setWipe(((clientX - rect.left) / rect.width) * 100, false);
      };
      wipeBox.addEventListener("pointerdown", (e) => {
        draggingWipe = true;
        wipeBox.classList.add("is-dragging");
        wipeBox.setPointerCapture(e.pointerId);
        updateFromClientX(e.clientX);
      });
      wipeBox.addEventListener("pointermove", (e) => {
        if (draggingWipe) updateFromClientX(e.clientX);
      });
      const endWipe = () => { draggingWipe = false; wipeBox.classList.remove("is-dragging"); };
      wipeBox.addEventListener("pointerup", endWipe);
      wipeBox.addEventListener("pointercancel", endWipe);

      $$("[data-wzoom]", mount).forEach((b) =>
        b.addEventListener("click", () => applyWipeZoom(Number(b.dataset.wzoom)))
      );

      function renderPointsTable(ov) {
        const drawer = $("#points-drawer", mount);
        if (!drawer || !pointsData) return;
        let rows = pointsData;
        if (filterToFrame && ov.frame !== null) {
          const matched = pointsData.filter(
            (r) => Number(r.frame) === ov.frame && (!ov.video || !r.video || String(r.video) === String(ov.video))
          );
          if (matched.length) rows = matched;
        }
        const hasDist = rows.some((r) => r.distance_px !== "" && r.distance_px !== undefined && r.distance_px !== null);
        const maxDist = hasDist ? Math.max(1, ...rows.map((r) => Number(r.distance_px) || 0)) : 1;
        const shownRows = rows.slice(0, 80);

        drawer.innerHTML = `
          <details class="points-fold">
            <summary>
              <span>${esc(t("pts_fold", { a: rows.length, b: pointsData.length }))}</span>
              <span class="mono" style="font-size:11.5px;color:var(--cobalt)">${esc(t("gt_expand"))}</span>
            </summary>
            <div class="points-drawer">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px">
                <span style="font-size:12.5px;color:var(--ink-muted)">${esc(t("pts_shown", { n: shownRows.length }))}</span>
                <div style="display:flex;gap:6px">
                  <button class="s-btn ${filterToFrame ? "active" : ""}" id="pts-filter-btn" type="button">
                    ${esc(filterToFrame ? t("pts_only_frame") : t("pts_all_frames"))}
                  </button>
                  <a class="s-btn" href="assets/${c.id}/files/calibration_points.csv" download>${esc(t("pts_dl"))}</a>
                </div>
              </div>
              <div class="points-table-wrap">
                <table class="points-table">
                  <thead>
                    <tr>
                      <th>视频 / 帧</th>
                      <th>特征点 Feature</th>
                      <th>2D 观测 (u, v)</th>
                      <th>3D 投影 (u, v)</th>
                      ${hasDist ? "<th>重投影误差 (px)</th>" : ""}
                    </tr>
                  </thead>
                  <tbody>
                    ${shownRows
                      .map((r) => {
                        const d = Number(r.distance_px);
                        const isNum = Number.isFinite(d) && r.distance_px !== "";
                        const barColor = !isNum ? "#64748b" : d < 1.5 ? "#157347" : d < 3.5 ? "#d97706" : "#c9302c";
                        const pct = isNum ? Math.min(100, (d / Math.max(maxDist, 5)) * 100) : 0;
                        return `
                          <tr>
                            <td>${esc(r.video || "video")} · f${esc(r.frame)}</td>
                            <td>${esc(r.feature)}</td>
                            <td style="color:var(--amber)">${r.observation_u !== "" ? `${r.observation_u}, ${r.observation_v}` : "—"}</td>
                            <td style="color:var(--cobalt)">${r.projection_u !== "" ? `${r.projection_u}, ${r.projection_v}` : "—"}</td>
                            ${
                              hasDist
                                ? `<td><div class="err-bar-cell">
                                    <span style="color:${barColor};min-width:54px;font-weight:600">${isNum ? d.toFixed(3) + " px" : "—"}</span>
                                    <div class="err-bar-track"><div class="err-bar-fill" style="width:${pct}%;background:${barColor}"></div></div>
                                  </div></td>`
                                : ""
                            }
                          </tr>`;
                      })
                      .join("")}
                  </tbody>
                </table>
              </div>
            </div>
          </details>
        `;
        $("#pts-filter-btn", drawer).addEventListener("click", () => {
          filterToFrame = !filterToFrame;
          renderPointsTable(c.svg_overlays[activeIdx]);
        });
      }

      $$("#svg-frame-pills .s-btn", mount).forEach((b) =>
        b.addEventListener("click", () => loadOverlay(Number(b.dataset.svgIdx)))
      );
      $$("[data-wipe]", mount).forEach((b) =>
        b.addEventListener("click", () => setWipe(Number(b.dataset.wipe), true))
      );
      $("#tog-obs", mount).addEventListener("click", () => { showObs = !showObs; applyLayers(); });
      $("#tog-pred", mount).addEventListener("click", () => { showPred = !showPred; applyLayers(); });
      loadOverlay(0);
    } else if (c.submission_imgs.length) {
      mount.innerHTML = `
        <div class="studio-card-head">
          <div class="studio-card-title"><span class="cobalt-dot"></span><span>${esc(c.overlay_legend)}</span></div>
          <span class="mono" style="font-size:11.5px;color:var(--ink-muted)">${esc(t("plates_hint"))}</span>
        </div>
        <div class="plates-grid">
          ${c.submission_imgs
            .map(
              (im, idx) => `
            <figure class="plate-card" data-plate-idx="${idx}">
              <img loading="lazy" decoding="async" src="${im.src_md || im.src}" alt="${esc(im.caption)}" />
              <figcaption><strong class="mono" style="color:var(--cobalt);margin-right:8px">${esc(im.label)}</strong>${esc(im.caption)}</figcaption>
            </figure>`
            )
            .join("")}
        </div>
      `;
      $$(".plate-card", mount).forEach((el) => {
        el.addEventListener("click", () => {
          openLightbox(
            c.submission_imgs.map((x) => ({ src: x.src, caption: `${x.label} · ${x.caption}` })),
            Number(el.dataset.plateIdx)
          );
        });
      });
    } else {
      mount.innerHTML = `<div style="padding:24px;color:var(--ink-muted)">本案例无额外叠图。</div>`;
    }
  }

  /* ==================== MODULE 5: Sync Video + Telemetry + 3D Orbit + Ortho Views ==================== */
  function mountSyncVideoStudio(c, trajData) {
    const mount = $("#sync-studio-mount");
    const isDualSync = c.id === "05" && c.videos.length >= 2;
    const isMultiMode = (c.id === "07" || c.id === "08") && c.videos.length >= 2;
    const isMultiRender = c.id === "09" && c.videos.length >= 2;
    const isOneBased = c.id === "09";

    let activeVideoIdx = 0;
    let currentFrame = 0;
    let rafId = null;
    let chartMode = c.id === "09" ? "forces" : "3d";
    let showHY4 = false;
    let hiddenSeries = new Set();
    let orbit = { yaw: 0.72, pitch: 0.48, zoom: 1, autoSpin: false, dragging: false, lastX: 0, lastY: 0 };
    let spinRafId = null;

    const topSwitcher =
      isMultiMode || isMultiRender
        ? `<div class="seg-tray" id="vid-mode-pills">
            ${c.videos
              .map((v, i) => `<button class="s-btn ${i === 0 ? "active" : ""}" type="button" data-vid-idx="${i}">${esc(v.label)}</button>`)
              .join("")}
          </div>`
        : `<div class="studio-card-title"><span class="cobalt-dot"></span><span>${isDualSync ? "同步双机位 A + B 联合回放" : esc(c.videos[0]?.label || "原始视频")}</span></div>`;

    const eventChips = getEventMarkers(c, trajData);

    mount.innerHTML = `
      <div class="studio-card-head">
        ${topSwitcher}
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <span class="frame-readout" id="sync-frame-readout">Frame ${isOneBased ? 1 : 0} / ${isOneBased ? c.videos[0]?.frames || 252 : (c.videos[0]?.frames || 1) - 1} · 0.00 s</span>
          <div class="seg-tray">
            <button class="s-btn" data-speed="0.25" type="button">0.25×</button>
            <button class="s-btn" data-speed="0.5" type="button">0.5×</button>
            <button class="s-btn active" data-speed="1" type="button">1×</button>
          </div>
        </div>
      </div>

      <div class="sync-studio">
        <div class="video-pane">
          ${c.frame_guide ? `<div class="frame-guide-strip"><b>逐帧对照建议</b>${esc(c.frame_guide)}</div>` : ""}
          ${
            isDualSync
              ? `<div class="dual-video-grid">
                  <div class="video-frame-box">
                    <span class="video-cam-tag">Camera A · ${c.videos[0].width}×${c.videos[0].height}</span>
                    <video id="main-video" src="${c.videos[0].src}" poster="${c.thumb_webp || c.thumb || ""}" playsinline webkit-playsinline preload="metadata"></video>
                  </div>
                  <div class="video-frame-box">
                    <span class="video-cam-tag">Camera B · ${c.videos[1].width}×${c.videos[1].height}</span>
                    <video id="sync-video-b" src="${c.videos[1].src}" playsinline webkit-playsinline muted preload="metadata"></video>
                  </div>
                </div>`
              : `<div class="video-frame-box">
                  <span class="video-cam-tag" id="vid-res-tag">${esc(c.videos[0]?.label || "")} · ${c.videos[0]?.width || 0}×${c.videos[0]?.height || 0} · ${c.videos[0]?.fps || 24} fps</span>
                  <video id="main-video" src="${c.videos[0]?.src || ""}" poster="${c.thumb_webp || c.thumb || ""}" playsinline webkit-playsinline preload="metadata" controls></video>
                </div>`
          }

          <div class="unified-scrubber" style="padding:10px 12px;border-radius:10px;border:0.5px solid var(--rule-soft)">
            <div class="unified-scrubber-row">
              <button class="s-btn active" id="vc-play" type="button">${esc(t("vc_play"))}</button>
              <button class="s-btn" id="vc-prev" type="button">−1</button>
              <input id="vc-frame-slider" type="range" min="0" max="${(c.videos[0]?.frames || 1) - 1}" value="0" aria-label="帧进度条" />
              <button class="s-btn" id="vc-next" type="button">+1</button>
              <button class="s-btn" id="vc-reset" type="button" style="display:none">归零</button>
              <input id="vc-frame-input" type="hidden" value="${isOneBased ? 1 : 0}" />
            </div>
            <div class="keyframe-bar" id="keyframe-bar"></div>
          </div>

          ${
            eventChips.length
              ? `<div class="event-jump-bar">
                  <span class="mono" style="font-size:11px;color:var(--ink-muted)">${esc(t("ev_label"))}</span>
                  ${eventChips
                    .map(
                      (ev) => `<button class="event-chip" type="button" data-jump-frame="${ev.frame}">${esc(ev.label)} (f${isOneBased ? ev.frame + 1 : ev.frame})</button>`
                    )
                    .join("")}
                </div>`
              : ""
          }
        </div>

        <div class="telemetry-pane" id="telemetry-pane">
          <div class="chart-tabs" id="chart-tabs-bar"></div>
          <div class="chart-canvas-wrap" id="chart-wrap">
            <canvas id="traj-canvas"></canvas>
          </div>
          <div class="canvas-hint" id="canvas-hint">点击或横向拖动曲线可实时精准跳帧</div>
          <div class="legend-row" id="traj-legend"></div>
          <div class="live-readouts" id="live-readouts"></div>
        </div>
      </div>
    `;

    const videoA = $("#main-video", mount);
    const videoB = $("#sync-video-b", mount);
    const playBtn = $("#vc-play", mount);
    const readoutEl = $("#sync-frame-readout", mount);
    const frameInput = $("#vc-frame-input", mount);
    const frameSlider = $("#vc-frame-slider", mount);
    const kfBar = $("#keyframe-bar", mount);

    function activeVideoMeta() { return c.videos[activeVideoIdx] || { fps: 24, frames: 100 }; }

    function renderKeyframeBar() {
      const sets = c.keyframe_sets || [];
      const keys = sets[isMultiMode ? activeVideoIdx : 0] || [];
      if (!keys.length) { kfBar.innerHTML = ""; return; }
      kfBar.innerHTML = `
        <span class="mono" style="font-size:11px;color:var(--ink-muted)">${esc(t("kf_label"))}</span>
        ${keys
          .map((k) => {
            const vf = isOneBased ? Math.max(0, k - 1) : k;
            return `<button class="kf-chip ${vf === currentFrame ? "active" : ""}" type="button" data-kf="${vf}">f${k}</button>`;
          })
          .join("")}
      `;
      $$("[data-kf]", kfBar).forEach((btn) => {
        btn.addEventListener("click", () => { videoA.pause(); seekToFrame(Number(btn.dataset.kf)); });
      });
    }

    let pendingSeekFrame = null;
    function seekToFrame(f) {
      const vm = activeVideoMeta();
      const clamped = Math.max(0, Math.min(vm.frames - 1, Math.round(f)));
      currentFrame = clamped;
      const t = clamped / vm.fps + 0.001;
      if (Number.isFinite(t)) {
        if (videoA.readyState >= 1) {
          videoA.currentTime = t;
          if (videoB && videoB.readyState >= 1) videoB.currentTime = t;
          pendingSeekFrame = null;
        } else {
          pendingSeekFrame = clamped;
          videoA.load();
        }
      }
      updateReadoutAndPlots();
    }
    STATE.seekVideoFn = (f) => { videoA.pause(); seekToFrame(f); };

    videoA.addEventListener("loadedmetadata", () => { if (pendingSeekFrame !== null) seekToFrame(pendingSeekFrame); });

    playBtn.addEventListener("click", () => {
      if (videoA.paused) {
        videoA.play();
        if (videoB) { videoB.currentTime = videoA.currentTime; videoB.play(); }
      } else {
        videoA.pause();
        if (videoB) videoB.pause();
      }
    });
    function startRafLoop() {
      if (rafId) return;
      const tick = () => {
        if (videoA.paused || videoA.ended) { rafId = null; return; }
        syncFromVideo();
        rafId = requestAnimationFrame(tick);
      };
      rafId = requestAnimationFrame(tick);
    }
    function stopRafLoop() {
      if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    }

    videoA.addEventListener("play", () => {
      playBtn.textContent = t("vc_pause");
      if (videoB) { videoB.currentTime = videoA.currentTime; videoB.play(); }
      startRafLoop();
    });
    videoA.addEventListener("pause", () => {
      playBtn.textContent = t("vc_play");
      if (videoB) videoB.pause();
      stopRafLoop();
    });
    videoA.addEventListener("ended", stopRafLoop);
    videoA.addEventListener("seeked", () => {
      if (videoB && Math.abs(videoB.currentTime - videoA.currentTime) > 0.06) videoB.currentTime = videoA.currentTime;
      syncFromVideo();
    });

    $("#vc-prev", mount).addEventListener("click", () => { videoA.pause(); seekToFrame(currentFrame - 1); });
    $("#vc-next", mount).addEventListener("click", () => { videoA.pause(); seekToFrame(currentFrame + 1); });
    $("#vc-reset", mount).addEventListener("click", () => { videoA.pause(); seekToFrame(0); });
    frameSlider.addEventListener("input", () => { videoA.pause(); seekToFrame(Number(frameSlider.value)); });
    frameInput.addEventListener("change", () => {
      const val = Number(frameInput.value);
      if (Number.isFinite(val)) { videoA.pause(); seekToFrame(isOneBased ? val - 1 : val); }
    });
    $$("[data-speed]", mount).forEach((b) => {
      b.addEventListener("click", () => {
        const sp = Number(b.dataset.speed);
        videoA.playbackRate = sp;
        if (videoB) videoB.playbackRate = sp;
        $$("[data-speed]", mount).forEach((x) => x.classList.toggle("active", x === b));
      });
    });
    $$("[data-jump-frame]", mount).forEach((b) => {
      b.addEventListener("click", () => { videoA.pause(); seekToFrame(Number(b.dataset.jumpFrame)); });
    });
    $$("#vid-mode-pills .s-btn", mount).forEach((b) => {
      b.addEventListener("click", () => {
        const vi = Number(b.dataset.vidIdx);
        activeVideoIdx = vi;
        $$("#vid-mode-pills .s-btn", mount).forEach((x, xi) => x.classList.toggle("active", xi === vi));
        const vm = c.videos[vi];
        videoA.pause();
        videoA.src = vm.src;
        videoA.load();
        currentFrame = 0;
        const tag = $("#vid-res-tag", mount);
        if (tag) tag.textContent = `${vm.label} · ${vm.width}×${vm.height} · ${vm.fps} fps`;
        frameInput.max = String(isOneBased ? vm.frames : vm.frames - 1);
        frameSlider.max = String(Math.max(0, vm.frames - 1));
        if (isMultiMode) { hiddenSeries.clear(); rebuildChartTabs(); }
        renderKeyframeBar();
        updateReadoutAndPlots();
      });
    });

    const canvas = $("#traj-canvas", mount);
    const chartWrap = $("#chart-wrap", mount);
    const tabsBar = $("#chart-tabs-bar", mount);
    const legendEl = $("#traj-legend", mount);
    const liveEl = $("#live-readouts", mount);
    const hintEl = $("#canvas-hint", mount);

    function get3DPathsSpec() {
      if (!trajData) return null;
      if (trajData.coords3d && trajData.coords3d.data.J4_X_mm) {
        const g = trajData.coords3d.data;
        return {
          count: trajData.coords3d.count, unit: "mm",
          paths: [
            { label: "肘点 J4 (mm)", x: g.J4_X_mm, y: g.J4_Y_mm, z: g.J4_Z_mm, color: seriesColor(1) },
            { label: "腕点 J6 (mm)", x: g.J6_X_mm, y: g.J6_Y_mm, z: g.J6_Z_mm, color: seriesColor(0) },
          ],
          links: [[0, 1]],
        };
      }
      if (trajData.coords3d && trajData.coords3d.data.tool_x) {
        const g = trajData.coords3d.data;
        return { count: trajData.coords3d.count, unit: "m", paths: [{ label: "末端工具中心 (m)", x: g.tool_x, y: g.tool_y, z: g.tool_z, color: seriesColor(0) }] };
      }
      if (trajData.coords3d && trajData.coords3d.data.tip_x_mm) {
        const g = trajData.coords3d.data;
        return { count: trajData.coords3d.count, unit: "mm", paths: [{ label: "指尖中点 (mm)", x: g.tip_x_mm, y: g.tip_y_mm, z: g.tip_z_mm, color: seriesColor(0) }] };
      }
      if (trajData.coords3d && trajData.coords3d.data.camera_x_mm) {
        const g = trajData.coords3d.data;
        return { count: trajData.coords3d.count, unit: "mm", paths: [{ label: "末端相机光心 (mm)", x: g.camera_x_mm, y: g.camera_y_mm, z: g.camera_z_mm, color: seriesColor(0) }] };
      }
      if (trajData.external_pose && trajData.eye_pose) {
        const isEye = activeVideoIdx === 1;
        const src = isEye ? trajData.eye_pose : trajData.external_pose;
        const ep = src.data;
        return {
          count: src.count, unit: "mm",
          paths: [{ label: isEye ? "末端视频光心 (mm)" : "外部视频光心 (mm)", x: ep.x_mm, y: ep.y_mm, z: ep.z_mm, color: isEye ? seriesColor(0) : seriesColor(1) }],
        };
      }
      if (trajData.forces) {
        const f = trajData.forces.data;
        return { count: trajData.forces.count, unit: "m", paths: [{ label: "仿真碗心轨迹 (m)", x: f.x_m, y: f.y_m, z: f.z_m, color: seriesColor(1) }] };
      }
      if ((c.id === "10" || c.id === "11") && trajData.trajectory) {
        const d = trajData.trajectory.data;
        return {
          count: trajData.trajectory.count, unit: "m",
          paths: [
            { label: "Arm 1 末端 (m)", x: d.a1_x, y: d.a1_y, z: d.a1_z, color: seriesColor(0) },
            { label: "Arm 2 末端 (m)", x: d.a2_x, y: d.a2_y, z: d.a2_z, color: seriesColor(2) },
            { label: "碗心轨迹 (m)", x: d.bowl_x, y: d.bowl_y, z: d.bowl_z, color: seriesColor(1) },
          ],
        };
      }
      if (c.id === "12" && trajData.trajectory && trajData.geometry) {
        const d = trajData.trajectory.data;
        const g = trajData.geometry.data;
        return {
          count: trajData.trajectory.count, unit: "m",
          paths: [
            { label: "肘部扫动 (m)", x: g.elbow_x, y: g.elbow_y, z: g.elbow_z, color: seriesColor(1) },
            { label: "腕部轨迹 (m)", x: g.wrist_x, y: g.wrist_y, z: g.wrist_z, color: seriesColor(2) },
            { label: "指尖 TCP (m)", x: d.tip_x, y: d.tip_y, z: d.tip_z, color: seriesColor(0) },
            { label: "碗沿中心 (m)", x: d.rim_x, y: d.rim_y, z: d.rim_z, color: seriesColor(4) },
          ],
          links: [[0, 1], [1, 2]],
        };
      }
      return null;
    }

    function getActiveChartSpec() {
      if (!trajData) return null;
      if (chartMode === "3d") { const p3 = get3DPathsSpec(); return p3 ? { type: "3d", ...p3 } : null; }
      if (chartMode === "ortho") { const p3 = get3DPathsSpec(); return p3 ? { type: "ortho", ...p3 } : null; }

      if (c.id === "09" && trajData.forces) {
        const f = trajData.forces.data;
        const count = trajData.forces.count;
        if (chartMode === "pads") {
          return {
            type: "2d", count, unit: " N",
            series: [
              { key: "pad1_in", label: "Arm1 内垫", values: f.pad1_inner_N, color: seriesColor(0), unit: " N" },
              { key: "pad1_out", label: "Arm1 外垫", values: f.pad1_outer_N, color: seriesColor(5), unit: " N" },
              { key: "pad2_in", label: "Arm2 内垫", values: f.pad2_inner_N, color: seriesColor(1), unit: " N" },
              { key: "pad2_out", label: "Arm2 外垫", values: f.pad2_outer_N, color: seriesColor(3), unit: " N" },
            ],
            events: eventChips,
          };
        }
        if (chartMode === "tilt") {
          return { type: "2d", count, unit: "°", zeroLine: true, series: [{ key: "pitch", label: "碗沿倾角 pitch_Y", values: f.pitch_Y_deg, color: seriesColor(1), unit: "°" }], events: eventChips };
        }
        return {
          type: "2d", count, unit: " N",
          series: [
            { key: "arm1_fz", label: "Arm 1 支撑力 Fz", values: f.arm1_Fz_N, color: seriesColor(0), unit: " N" },
            { key: "arm2_fz", label: "Arm 2 支撑力 Fz", values: f.arm2_Fz_N, color: seriesColor(1), unit: " N" },
            { key: "table_fz", label: "桌面支撑力 Fz", values: f.table_Fz_N, color: seriesColor(4), unit: " N" },
          ],
          events: eventChips,
        };
      }

      if (trajData.primary) {
        const d = trajData.primary.data;
        const cols = trajData.primary.columns.filter((k) => k !== "frame_index" && k !== "frame");
        const series = cols.map((col, idx) => ({
          key: col, label: col.replace("_deg", "").toUpperCase(), values: d[col], color: seriesColor(idx), unit: "°", dashed: false,
        }));
        if (c.id === "01" && showHY4 && trajData.hy4) {
          cols.forEach((col, idx) => {
            series.push({
              key: `hy4_${col}`, label: `HY4 ${col.replace("_deg", "").toUpperCase()}`, values: trajData.hy4.data[col], color: seriesColor(idx), unit: "°", dashed: true,
            });
          });
        }
        return { type: "2d", count: trajData.primary.count, unit: "°", series, events: [] };
      }

      if (trajData.external && trajData.eye_joints) {
        const src = activeVideoIdx === 1 ? trajData.eye_joints : trajData.external;
        const cols = src.columns.filter((k) => k !== "frame_index");
        return {
          type: "2d", count: src.count, unit: "°",
          series: cols.map((col, idx) => ({ key: col, label: col.replace("_deg", "").toUpperCase(), values: src.data[col], color: seriesColor(idx), unit: "°" })),
          events: [],
        };
      }

      if ((c.id === "10" || c.id === "11") && trajData.trajectory) {
        const d = trajData.trajectory.data, count = trajData.trajectory.count;
        if (chartMode === "tilt") {
          return {
            type: "2d", count, unit: "°", zeroLine: true,
            series: [
              { key: "beta_deg", label: "碗沿 A→B 倾角 β", values: d.beta_deg, color: seriesColor(1), unit: "°" },
              { key: "alpha_deg", label: "侧向倾角 α", values: d.alpha_deg, color: seriesColor(0), unit: "°" },
            ],
            events: eventChips,
          };
        }
        const prefix = chartMode === "arm2" ? "a2_q" : "a1_q";
        return {
          type: "2d", count, unit: "°",
          series: [1, 2, 3, 4, 5, 6, 7].map((j, idx) => ({ key: `${prefix}${j}`, label: `${chartMode === "arm2" ? "A2" : "A1"}·J${j}`, values: d[`${prefix}${j}`], color: seriesColor(idx), unit: "°" })),
          events: eventChips,
        };
      }

      if (c.id === "12" && trajData.trajectory) {
        const d = trajData.trajectory.data, count = trajData.trajectory.count;
        if (chartMode === "tilt") {
          return {
            type: "2d", count, unit: "°", zeroLine: true,
            series: [
              { key: "tilt_deg", label: "总倾角 tilt", values: d.tilt_deg, color: seriesColor(1), unit: "°" },
              { key: "tilt_x_deg", label: "X 向倾角", values: d.tilt_x_deg, color: seriesColor(0), unit: "°" },
            ],
            events: eventChips,
          };
        }
        return {
          type: "2d", count, unit: "°",
          series: [1, 2, 3, 4, 5, 6, 7].map((j, idx) => ({ key: `q${j}_deg`, label: `J${j}`, values: d[`q${j}_deg`], color: seriesColor(idx), unit: "°" })),
          events: eventChips,
        };
      }
      return null;
    }

    function rebuildChartTabs() {
      let buttons = [];
      if (c.id === "09") {
        buttons = [
          { id: "forces", label: t("tab_forces") },
          { id: "pads", label: t("tab_pads") },
          { id: "tilt", label: t("tab_tilt") },
          { id: "3d", label: t("tab_3d") },
          { id: "ortho", label: t("tab_ortho") },
        ];
      } else if (c.id === "10" || c.id === "11") {
        buttons = [
          { id: "3d", label: t("tab_3d") },
          { id: "tilt", label: t("tab_tilt") },
          { id: "ortho", label: t("tab_ortho") },
          { id: "joints", label: t("tab_arm1") },
          { id: "arm2", label: t("tab_arm2") },
        ];
      } else if (c.id === "12") {
        buttons = [
          { id: "3d", label: t("tab_3d") },
          { id: "ortho", label: t("tab_ortho") },
          { id: "tilt", label: t("tab_tilt") },
          { id: "joints", label: t("tab_joints") },
        ];
      } else {
        buttons = [
          { id: "3d", label: t("tab_3d") },
          { id: "ortho", label: t("tab_ortho") },
          { id: "joints", label: c.id === "01" ? "J2 / J4 / J6" : t("tab_joints") },
        ];
      }

      tabsBar.innerHTML = `
        <div class="seg-tray">
          ${buttons.map((b) => `<button class="s-btn ${chartMode === b.id ? "active" : ""}" data-chart-mode="${b.id}" type="button">${esc(b.label)}</button>`).join("")}
        </div>
        <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center">
          ${
            chartMode === "3d"
              ? `<button class="s-btn ${orbit.autoSpin ? "active" : ""}" id="orbit-spin" type="button">${esc(t("orbit_spin"))}</button>
                 <button class="s-btn" id="orbit-reset" type="button">${esc(t("orbit_reset"))}</button>`
              : ""
          }
          ${
            c.id === "01" && chartMode === "joints"
              ? `<button class="s-btn amber ${showHY4 ? "active" : ""}" id="toggle-hy4" type="button">${esc(showHY4 ? t("hy4_on") : t("hy4_add"))}</button>`
              : ""
          }
        </div>
      `;

      $$("[data-chart-mode]", tabsBar).forEach((b) => {
        b.addEventListener("click", () => {
          chartMode = b.dataset.chartMode;
          if (chartMode !== "3d") stopOrbitSpin();
          hiddenSeries.clear();
          rebuildChartTabs();
          updateReadoutAndPlots();
        });
      });
      const hy4Btn = $("#toggle-hy4", tabsBar);
      if (hy4Btn) hy4Btn.addEventListener("click", () => { showHY4 = !showHY4; rebuildChartTabs(); updateReadoutAndPlots(); });
      const spinBtn = $("#orbit-spin", tabsBar);
      if (spinBtn) spinBtn.addEventListener("click", () => {
        if (orbit.autoSpin) stopOrbitSpin();
        else startOrbitSpin();
        rebuildChartTabs();
      });
      const resetBtn = $("#orbit-reset", tabsBar);
      if (resetBtn) resetBtn.addEventListener("click", () => {
        orbit.yaw = 0.72; orbit.pitch = 0.48; orbit.zoom = 1;
        drawCanvas(getActiveChartSpec());
      });
    }

    function startOrbitSpin() {
      orbit.autoSpin = true;
      if (spinRafId) return;
      const tick = () => {
        if (!orbit.autoSpin) { spinRafId = null; return; }
        if (!orbit.dragging && chartMode === "3d") {
          orbit.yaw += 0.007;
          drawCanvas(getActiveChartSpec());
        }
        spinRafId = requestAnimationFrame(tick);
      };
      spinRafId = requestAnimationFrame(tick);
    }
    function stopOrbitSpin() {
      orbit.autoSpin = false;
      if (spinRafId) { cancelAnimationFrame(spinRafId); spinRafId = null; }
    }

    function renderLegendAndReadouts(spec) {
      if (!spec) return;
      if (spec.type === "2d") {
        legendEl.innerHTML = spec.series
          .map(
            (s) => `
          <button class="legend-pill ${hiddenSeries.has(s.key) ? "off" : ""}" data-skey="${s.key}" type="button">
            <span class="legend-swatch" style="background:${s.color};${s.dashed ? "border:1.5px dashed " + s.color + ";background:transparent" : ""}"></span>
            <span>${esc(s.label)}</span>
          </button>`
          )
          .join("");
        $$(".legend-pill", legendEl).forEach((p) => {
          p.addEventListener("click", () => {
            const k = p.dataset.skey;
            if (hiddenSeries.has(k)) hiddenSeries.delete(k); else hiddenSeries.add(k);
            updateReadoutAndPlots();
          });
        });

        const fIdx = Math.max(0, Math.min(spec.count - 1, currentFrame));
        liveEl.innerHTML = spec.series
          .filter((s) => !hiddenSeries.has(s.key))
          .slice(0, 8)
          .map((s) => {
            const val = s.values[fIdx];
            return `<div class="readout-box"><small style="color:${s.color}">${esc(s.label)}</small><strong>${val !== null && val !== undefined ? val.toFixed(2) + s.unit : "—"}</strong></div>`;
          })
          .join("");
      } else {
        legendEl.innerHTML = spec.paths
          .map((p) => `<span class="legend-pill"><span class="legend-swatch" style="background:${p.color}"></span><span>${esc(p.label)}</span></span>`)
          .join("");
        const fIdx = Math.max(0, Math.min(spec.count - 1, currentFrame));
        liveEl.innerHTML = spec.paths
          .map((p) => `<div class="readout-box"><small style="color:${p.color}">${esc(p.label)}</small><strong style="font-size:12px">(${p.x[fIdx]?.toFixed(spec.unit === "m" ? 3 : 1)}, ${p.y[fIdx]?.toFixed(spec.unit === "m" ? 3 : 1)}, ${p.z[fIdx]?.toFixed(spec.unit === "m" ? 3 : 1)})</strong></div>`)
          .join("");
      }
    }

    function drawCanvas(spec) {
      if (!canvas || !spec) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(240, chartWrap.clientWidth);
      const h = Math.max(220, chartWrap.clientHeight);
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      chartWrap.classList.toggle("canvas-3d", spec.type === "3d");
      if (hintEl) {
        const touch = isTouchDevice();
        hintEl.textContent =
          spec.type === "3d"
            ? (touch ? t("hint_3d_touch") : t("hint_3d_mouse"))
            : spec.type === "ortho"
            ? t("hint_ortho")
            : (touch ? t("hint_2d_touch") : t("hint_2d_mouse"));
      }

      if (spec.type === "3d") draw3DOrbit(ctx, w, h, spec, currentFrame, orbit);
      else if (spec.type === "ortho") drawOrthoViews(ctx, w, h, spec, currentFrame);
      else draw2DChart(ctx, w, h, spec, currentFrame, hiddenSeries, isOneBased);
    }

    function updateReadoutAndPlots() {
      const vm = activeVideoMeta();
      const dispF = isOneBased ? currentFrame + 1 : currentFrame;
      const dispMax = isOneBased ? vm.frames : vm.frames - 1;
      readoutEl.textContent = `Frame ${dispF} / ${dispMax} · ${(currentFrame / vm.fps).toFixed(2)} s`;
      if (document.activeElement !== frameInput) frameInput.value = String(dispF);
      if (frameSlider) frameSlider.value = String(currentFrame);
      $$("[data-kf]", kfBar).forEach((btn) => btn.classList.toggle("active", Number(btn.dataset.kf) === currentFrame));
      const spec = getActiveChartSpec();
      renderLegendAndReadouts(spec);
      drawCanvas(spec);
    }

    function syncFromVideo() {
      const vm = activeVideoMeta();
      const f = Math.max(0, Math.min(vm.frames - 1, Math.round(videoA.currentTime * vm.fps)));
      if (f !== currentFrame) { currentFrame = f; updateReadoutAndPlots(); }
    }

    let scrubbing = false;
    const scrubAtClientX = (clientX) => {
      const spec = getActiveChartSpec();
      if (!spec || spec.type !== "2d") return;
      const rect = canvas.getBoundingClientRect();
      const padL = 52, padR = 16;
      const ratio = Math.max(0, Math.min(1, (clientX - rect.left - padL) / (rect.width - padL - padR)));
      videoA.pause();
      seekToFrame(Math.round(ratio * (spec.count - 1)));
    };
    canvas.addEventListener("pointerdown", (e) => {
      const spec = getActiveChartSpec();
      if (!spec) return;
      canvas.setPointerCapture(e.pointerId);
      if (spec.type === "3d") { orbit.dragging = true; orbit.lastX = e.clientX; orbit.lastY = e.clientY; }
      else if (spec.type === "2d") { scrubbing = true; scrubAtClientX(e.clientX); }
    });
    canvas.addEventListener("pointermove", (e) => {
      if (orbit.dragging) {
        orbit.yaw += (e.clientX - orbit.lastX) * 0.008;
        orbit.pitch = Math.max(-1.35, Math.min(1.35, orbit.pitch + (e.clientY - orbit.lastY) * 0.008));
        orbit.lastX = e.clientX; orbit.lastY = e.clientY;
        drawCanvas(getActiveChartSpec());
      } else if (scrubbing) scrubAtClientX(e.clientX);
    });
    const endPointer = () => { scrubbing = false; orbit.dragging = false; };
    canvas.addEventListener("pointerup", endPointer);
    canvas.addEventListener("pointercancel", endPointer);
    canvas.addEventListener("wheel", (e) => {
      const spec = getActiveChartSpec();
      if (!spec || spec.type !== "3d") return;
      e.preventDefault();
      orbit.zoom = Math.max(0.6, Math.min(2.2, +(orbit.zoom + (e.deltaY < 0 ? 0.1 : -0.1)).toFixed(2)));
      drawCanvas(spec);
    }, { passive: false });

    const onStudioKey = (e) => {
      if (!$("#lightbox").hidden || !$("#appendix-modal").hidden) return;
      if (document.activeElement && ["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
      if (e.key === ",") { videoA.pause(); seekToFrame(currentFrame - 1); }
      else if (e.key === ".") { videoA.pause(); seekToFrame(currentFrame + 1); }
    };
    window.addEventListener("keydown", onStudioKey);

    const onRedraw = () => updateReadoutAndPlots();
    window.addEventListener("resize", onRedraw);
    window.addEventListener("astra-theme-change", onRedraw);

    rebuildChartTabs();
    renderKeyframeBar();
    updateReadoutAndPlots();

    return () => {
      stopRafLoop();
      stopOrbitSpin();
      window.removeEventListener("keydown", onStudioKey);
      window.removeEventListener("resize", onRedraw);
      window.removeEventListener("astra-theme-change", onRedraw);
    };
  }

  function getEventMarkers(c, trajData) {
    if (c.id === "09") {
      return [
        { key: "tilt1", label: "右低 8.9°", frame: 121, color: "#0071e3" },
        { key: "shared", label: "双臂共持", frame: 137, color: "#d97706" },
        { key: "tilt2", label: "左低 9.2°", frame: 193, color: "#c9302c" },
      ];
    }
    if (!trajData || !trajData.events) return [];
    const ev = trajData.events;
    const map = [
      ["lift", "离桌", "#0071e3"],
      ["shared_start", "共持", "#d97706"],
      ["giver_release", "松爪", "#c9302c"],
      ["lowered", "落桌", "#6d28d9"],
    ];
    const out = [];
    for (const [k, label, color] of map) {
      if (ev[k] && ev[k].frame !== undefined) out.push({ key: k, label, frame: ev[k].frame, interval: ev[k].interval, color });
    }
    if (c.id === "12") {
      out.push({ key: "ns_start", label: "零空间起点", frame: 96, color: "#d97706" });
      out.push({ key: "ns_end", label: "零空间终点", frame: 139, color: "#0071e3" });
    }
    return out;
  }

  /* ==================== Theme-Aware 2D Chart (Staggered Event Labels!) ==================== */
  function draw2DChart(ctx, w, h, spec, curFrame, hiddenSeries, isOneBased = false) {
    const dark = isDark();
    const padL = 52, padR = 16, padT = 32, padB = 28;
    const pw = w - padL - padR, ph = h - padT - padB;

    const visible = spec.series.filter((s) => !hiddenSeries.has(s.key));
    let minV = Infinity, maxV = -Infinity;
    for (const s of visible) {
      for (const v of s.values) {
        if (v !== null && v !== undefined) {
          if (v < minV) minV = v;
          if (v > maxV) maxV = v;
        }
      }
    }
    if (!Number.isFinite(minV)) { minV = -10; maxV = 10; }
    const span = Math.max(2, maxV - minV);
    minV -= span * 0.08;
    maxV += span * 0.08;

    const xOf = (i) => padL + (i / Math.max(1, spec.count - 1)) * pw;
    const yOf = (v) => padT + (1 - (v - minV) / (maxV - minV)) * ph;

    ctx.strokeStyle = dark ? "rgba(255,255,255,0.09)" : "rgba(17,18,20,0.08)";
    ctx.lineWidth = 1;
    ctx.font = "11px JetBrains Mono, monospace";
    ctx.fillStyle = dark ? "rgba(243,244,246,0.52)" : "rgba(17,18,20,0.48)";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let t = 0; t <= 5; t++) {
      const val = minV + (t / 5) * (maxV - minV);
      const y = yOf(val);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText(`${val.toFixed(span < 15 ? 1 : 0)}${spec.unit || ""}`, padL - 7, y);
    }

    if (spec.zeroLine && minV < 0 && maxV > 0) {
      const y0 = yOf(0);
      ctx.strokeStyle = dark ? "rgba(255,255,255,0.24)" : "rgba(17,18,20,0.25)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(padL, y0); ctx.lineTo(w - padR, y0); ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i <= 6; i++) {
      const f = Math.round((i / 6) * (spec.count - 1));
      ctx.fillText(`f${isOneBased ? f + 1 : f}`, xOf(f), h - padB + 8);
    }

    // Event vertical lines with automatic 2-row horizontal de-collision!
    const evSorted = [...(spec.events || [])].sort((a, b) => a.frame - b.frame);
    let lastRow0Right = -999;
    for (const ev of evSorted) {
      const x = xOf(ev.frame);
      ctx.strokeStyle = ev.color + "77";
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = ev.color;
      ctx.font = "600 10px JetBrains Mono, monospace";
      const tw = ctx.measureText(ev.label).width;
      const leftEdge = x - tw / 2;
      let yLbl = 5;
      if (leftEdge < lastRow0Right + 6) {
        yLbl = 18;
      } else {
        lastRow0Right = x + tw / 2;
      }
      ctx.textAlign = "center";
      ctx.fillText(ev.label, x, yLbl);
    }

    for (const s of visible) {
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.dashed ? 1.5 : 2;
      if (s.dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < s.values.length; i++) {
        const v = s.values[i];
        if (v === null || v === undefined) { started = false; continue; }
        const x = xOf(i), y = yOf(v);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }

    const fi = Math.max(0, Math.min(spec.count - 1, curFrame));
    const px = xOf(fi);
    ctx.strokeStyle = dark ? "#6eb8ff" : "#0071e3";
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, h - padB); ctx.stroke();

    for (const s of visible) {
      const v = s.values[fi];
      if (v === null || v === undefined) continue;
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(px, yOf(v), 3.8, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = dark ? "#0c1017" : "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }

  /* ==================== Theme-Aware Equal-Scale Three-View Orthogonal Projections ==================== */
  function drawOrthoViews(ctx, w, h, spec, curFrame) {
    const dark = isDark();
    const planes = [
      { title: "XZ 正视", a: "x", b: "z", la: "X", lb: "Z" },
      { title: "XY 俯视", a: "x", b: "y", la: "X", lb: "Y" },
      { title: "YZ 侧视", a: "y", b: "z", la: "Y", lb: "Z" },
    ];
    const gap = 10, padOuter = 10;
    const panelW = (w - padOuter * 2 - gap * 2) / 3;
    const panelH = h - padOuter * 2;
    const fi = Math.max(0, Math.min(spec.count - 1, curFrame));

    planes.forEach((pl, pi) => {
      const ox = padOuter + pi * (panelW + gap), oy = padOuter;
      ctx.fillStyle = dark ? "#121721" : "#ffffff";
      ctx.strokeStyle = dark ? "rgba(255,255,255,0.12)" : "rgba(17,18,20,0.10)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(ox, oy, panelW, panelH, 8);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = dark ? "rgba(243,244,246,0.7)" : "rgba(17,18,20,0.68)";
      ctx.font = "600 11px JetBrains Mono, monospace";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(pl.title, ox + 10, oy + 8);

      let minA = Infinity, maxA = -Infinity, minB = Infinity, maxB = -Infinity;
      for (const p of spec.paths) {
        const arrA = p[pl.a], arrB = p[pl.b];
        for (let i = 0; i < arrA.length; i++) {
          if (arrA[i] < minA) minA = arrA[i]; if (arrA[i] > maxA) maxA = arrA[i];
          if (arrB[i] < minB) minB = arrB[i]; if (arrB[i] > maxB) maxB = arrB[i];
        }
      }
      const midA = (minA + maxA) / 2, midB = (minB + maxB) / 2;
      const innerL = ox + 14, innerT = oy + 28, innerW = panelW - 28, innerH = panelH - 46;
      const scale = Math.min(innerW / Math.max(1e-3, maxA - minA), innerH / Math.max(1e-3, maxB - minB)) * 0.86;
      const px = (v) => innerL + innerW / 2 + (v - midA) * scale;
      const py = (v) => innerT + innerH / 2 - (v - midB) * scale;

      ctx.strokeStyle = dark ? "rgba(255,255,255,0.08)" : "rgba(17,18,20,0.07)";
      ctx.beginPath();
      ctx.moveTo(innerL, innerT + innerH / 2); ctx.lineTo(innerL + innerW, innerT + innerH / 2);
      ctx.moveTo(innerL + innerW / 2, innerT); ctx.lineTo(innerL + innerW / 2, innerT + innerH);
      ctx.stroke();

      for (const p of spec.paths) {
        const arrA = p[pl.a], arrB = p[pl.b];
        ctx.strokeStyle = p.color;
        ctx.lineWidth = 1.75;
        ctx.beginPath();
        for (let i = 0; i < arrA.length; i++) {
          const x = px(arrA[i]), y = py(arrB[i]);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();

        const cx = px(arrA[fi]), cy = py(arrB[fi]);
        ctx.fillStyle = "rgba(217, 119, 6, 0.25)";
        ctx.beginPath(); ctx.arc(cx, cy, 8, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#ea580c";
        ctx.beginPath(); ctx.arc(cx, cy, 4.2, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }

      ctx.fillStyle = dark ? "rgba(243,244,246,0.45)" : "rgba(17,18,20,0.42)";
      ctx.font = "10px JetBrains Mono, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(`${pl.la}/${pl.lb} (${spec.unit}) · 等比`, ox + panelW - 9, oy + panelH - 6);
    });
  }

  /* ==================== Theme-Aware 3D Spatial Trajectory Orbit Renderer ==================== */
  function draw3DOrbit(ctx, w, h, spec, curFrame, orbit) {
    const dark = isDark();
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const p of spec.paths) {
      for (let i = 0; i < p.x.length; i++) {
        const x = p.x[i], y = p.y[i], z = p.z[i];
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      }
    }
    const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2, cz = (minZ + maxZ) / 2;
    const radius = Math.max(1e-3, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.55);

    const cosY = Math.cos(orbit.yaw), sinY = Math.sin(orbit.yaw);
    const cosP = Math.cos(orbit.pitch), sinP = Math.sin(orbit.pitch);
    const scale = Math.min(w, h) * 0.42 * (orbit.zoom || 1);

    function project(x, y, z) {
      const nx = (x - cx) / radius, ny = (y - cy) / radius, nz = (z - cz) / radius;
      const rx = nx * cosY - ny * sinY, ry = nx * sinY + ny * cosY;
      const rz = nz * cosP - ry * sinP, depth = nz * sinP + ry * cosP;
      const persp = 3.2 / (3.2 - depth * 0.55);
      return { sx: w * 0.5 + rx * scale * persp, sy: h * 0.52 - rz * scale * persp, depth };
    }

    ctx.strokeStyle = dark ? "rgba(255,255,255,0.09)" : "rgba(17,18,20,0.08)";
    ctx.lineWidth = 1;
    const gSpan = radius * 1.1;
    for (let i = 0; i <= 6; i++) {
      const t = -1 + (2 * i) / 6;
      const a = project(cx + t * gSpan, cy - gSpan, minZ), b = project(cx + t * gSpan, cy + gSpan, minZ);
      ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
      const c1 = project(cx - gSpan, cy + t * gSpan, minZ), c2 = project(cx + gSpan, cy + t * gSpan, minZ);
      ctx.beginPath(); ctx.moveTo(c1.sx, c1.sy); ctx.lineTo(c2.sx, c2.sy); ctx.stroke();
    }

    const orig = project(cx - gSpan * 0.9, cy - gSpan * 0.9, minZ);
    const axes = [
      { pt: project(cx - gSpan * 0.5, cy - gSpan * 0.9, minZ), col: "#c9302c", lbl: "X" },
      { pt: project(cx - gSpan * 0.9, cy - gSpan * 0.5, minZ), col: "#157347", lbl: "Y" },
      { pt: project(cx - gSpan * 0.9, cy - gSpan * 0.9, minZ + gSpan * 0.4), col: "#0071e3", lbl: "Z" },
    ];
    ctx.font = "600 11px JetBrains Mono, monospace";
    for (const ax of axes) {
      ctx.strokeStyle = ax.col; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(orig.sx, orig.sy); ctx.lineTo(ax.pt.sx, ax.pt.sy); ctx.stroke();
      ctx.fillStyle = ax.col; ctx.fillText(ax.lbl, ax.pt.sx + 4, ax.pt.sy);
    }

    const fi = Math.max(0, Math.min(spec.count - 1, curFrame));
    const curPts = [];
    for (const p of spec.paths) {
      ctx.strokeStyle = p.color + "38"; ctx.lineWidth = 1.4;
      ctx.beginPath();
      for (let i = 0; i < p.x.length; i++) {
        const pr = project(p.x[i], p.y[i], p.z[i]);
        if (i === 0) ctx.moveTo(pr.sx, pr.sy); else ctx.lineTo(pr.sx, pr.sy);
      }
      ctx.stroke();

      ctx.strokeStyle = p.color; ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let i = 0; i <= fi; i++) {
        const pr = project(p.x[i], p.y[i], p.z[i]);
        if (i === 0) ctx.moveTo(pr.sx, pr.sy); else ctx.lineTo(pr.sx, pr.sy);
      }
      ctx.stroke();
      curPts.push({ p, pr: project(p.x[fi], p.y[fi], p.z[fi]) });
    }

    if (spec.links) {
      ctx.strokeStyle = dark ? "rgba(255,255,255,0.8)" : "rgba(17,18,20,0.72)";
      ctx.lineWidth = 2.4;
      for (const [a, b] of spec.links) {
        if (curPts[a] && curPts[b]) {
          ctx.beginPath(); ctx.moveTo(curPts[a].pr.sx, curPts[a].pr.sy); ctx.lineTo(curPts[b].pr.sx, curPts[b].pr.sy); ctx.stroke();
        }
      }
    }

    for (const item of curPts) {
      const { sx, sy } = item.pr;
      ctx.fillStyle = item.p.color + "30";
      ctx.beginPath(); ctx.arc(sx, sy, 10, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = item.p.color;
      ctx.beginPath(); ctx.arc(sx, sy, 4.8, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5; ctx.stroke();
    }
  }

  /* ==================== MODULE 6: Unified Archival Folder-Tab Reader (GT Verification, Visual Guide, Tech Math, Guide, Q&A, Code) ==================== */
  function mountDocsTabs(c) {
    const mount = $("#docs-mount");
    const tabs = [];
    if (c.gt) tabs.push({ id: "gt", label: c.gt.status === "no_gt" ? t("gt_status_warn") : c.gt.status === "physics_verified" ? t("tab_gt_phys") : t("tab_gt") });
    tabs.push({ id: "visual", label: t("tab_visual") });
    tabs.push({ id: "tech", label: t("tab_tech") });
    if (c.reading_guide && c.reading_guide.length) tabs.push({ id: "guide", label: `${t("tab_guide")} (${c.reading_guide.length})` });
    tabs.push({ id: "qa", label: `${t("tab_qa")} (${c.qa_rounds.length})` });
    tabs.push({ id: "task", label: t("tab_task") });
    const seenTitles = new Set();
    const seenMd = new Set();
    c.reports.forEach((r, ri) => {
      const mdKey = (r.markdown || "").trim();
      if (mdKey && seenMd.has(mdKey)) return;
      if (mdKey) seenMd.add(mdKey);
      const lbl = seenTitles.has(r.title) ? `${r.title} (${r.filename})` : r.title;
      seenTitles.add(r.title);
      tabs.push({ id: `report_${ri}`, label: lbl });
    });
    tabs.push({ id: "code", label: `${t("tab_code")} (${c.downloads.length})` });

    let activeTab = c.gt ? "gt" : "visual";

    function enhanceFrameJumps(htmlStr) {
      return htmlStr.replace(/第\s*(\d+(?:[、,，]\s*\d+)*)\s*帧/g, (_, listStr) => {
        const nums = listStr.split(/[、,，]\s*/).map((s) => s.trim()).filter(Boolean);
        return nums
          .map((num) => `<button class="inline-frame-jump" type="button" data-inline-frame="${num}" title="跳转到视频第 ${num} 帧">▶ 第 ${num} 帧</button>`)
          .join(" ");
      });
    }

    function renderGtTab(gt) {
      const isWarn = gt.status === "no_gt";
      return `
        <div class="gt-tab-wrap">
          <div class="gt-banner ${isWarn ? "is-warn" : ""}">
            <div class="gt-banner-top">
              <span class="gt-status-pill ${isWarn ? "warn" : "ok"}">${esc(I18N.isEn() ? (isWarn ? t("gt_status_warn") : gt.status === "physics_verified" ? t("tab_gt_phys") : t("hero_gt_ok")) : gt.status_label)}</span>
              <span class="mono" style="font-size:12px;color:var(--ink-muted)">${esc(t("gt_local_pkg"))}${esc(gt.local_version)}</span>
            </div>
            <h3>${esc(cGtHead(c))}</h3>
            <p>${esc(cGtPair(c))}</p>
          </div>

          <div class="gt-kpi-grid">
            ${(gt.kpis || [])
              .map(
                (k) => `
              <div class="gt-kpi-card ${k.accent ? "accent" : ""}">
                <small>${esc(k.label)}</small>
                <strong>${esc(k.value)}</strong>
              </div>`
              )
              .join("")}
          </div>

          ${
            gt.table
              ? `<div class="gt-block">
                  <h4>${esc(gt.table.title)}</h4>
                  <div class="table-scroll-wrap">
                    <table class="gt-table num">
                      <thead><tr>${gt.table.headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead>
                      <tbody>
                        ${gt.table.rows
                          .map(
                            (r) => `<tr>${r
                              .map((cell, ci) => {
                                let cls = "";
                                if (ci > 0 && /°$/.test(String(cell).trim())) {
                                  const num = parseFloat(String(cell).replace("−", "-"));
                                  if (Number.isFinite(num) && Math.abs(num) <= 1.5 && gt.table.title.includes("MAE")) cls = "gt-cell-good";
                                  else if (Number.isFinite(num) && Math.abs(num) >= 10 && gt.table.title.includes("MAE")) cls = "gt-cell-warn";
                                }
                                return `<td${cls ? ` class="${cls}"` : ""}>${esc(cell)}</td>`;
                              })
                              .join("")}</tr>`
                          )
                          .join("")}
                      </tbody>
                    </table>
                  </div>
                  ${gt.table.note ? `<p class="gt-table-note">${esc(gt.table.note)}</p>` : ""}
                </div>`
              : ""
          }

          ${
            gt.svg_chart && gt.svg_chart.svg
              ? `<figure class="gt-svg-fig">
                  <figcaption>
                    <strong>${esc(gt.svg_chart.title)}</strong>
                    <span class="gt-svg-legend"><i class="leg-gt">${esc(gt.svg_chart.legend_gt || "━━ GT 真值")}</i><i class="leg-sub">${esc(gt.svg_chart.legend_sub || "┄┄ Astra 主答")}</i></span>
                  </figcaption>
                  <div class="gt-svg-box">${gt.svg_chart.svg}</div>
                </figure>`
              : ""
          }

          <div class="gt-block">
            <h4>${esc(t("gt_analysis_h4"))}</h4>
            <ul class="gt-analysis-list">
              ${(gt.analysis || []).map((p) => `<li>${esc(p)}</li>`).join("")}
            </ul>
          </div>

          <div class="gt-provenance mono">
            <span>${esc(t("gt_source_lbl"))}<code>${esc(gt.source_gt)}</code></span>
          </div>
        </div>
      `;
    }

    function renderTabBody() {
      const body = $("#doc-pane-body", mount);
      if (activeTab === "gt" && c.gt) {
        body.innerHTML = renderGtTab(c.gt);
      } else if (activeTab === "visual") {
        body.innerHTML = `
          <div class="answer-banner"><small>求解结论</small><p>${esc(c.answer_summary)}</p></div>
          ${c.note ? `<div class="audit-callout"><span class="audit-callout-badge">误差边界</span><p>${esc(c.note)}</p></div>` : ""}
          <div class="prose">${renderMarkdown(c.visual_guide_md)}</div>`;
      } else if (activeTab === "tech") {
        body.innerHTML = `<div class="prose">${renderMarkdown(c.tech_detail_md, { addHeadingIds: true })}</div>`;
      } else if (activeTab === "guide") {
        body.innerHTML = `
          <div class="reading-guide-list">
            ${c.reading_guide
              .map(
                (item, i) => `
              <div class="rg-card">
                <span class="rg-num">0${i + 1}</span>
                <div class="rg-body">${enhanceFrameJumps(renderMarkdown(item))}</div>
              </div>`
              )
              .join("")}
          </div>`;
        $$("[data-inline-frame]", body).forEach((btn) => {
          btn.addEventListener("click", () => {
            const rawF = Number(btn.dataset.inlineFrame);
            const targetF = c.id === "09" ? Math.max(0, rawF - 1) : rawF;
            const sec = document.getElementById("sec-studio");
            if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
            if (STATE.seekVideoFn) STATE.seekVideoFn(targetF);
          });
        });
      } else if (activeTab === "qa") {
        body.innerHTML = `
          <div class="qa-thread">
            ${c.qa_rounds
              .map(
                (r) => `
              <div class="qa-round">
                <div class="qa-round-head">${esc(r.title)}</div>
                ${r.user ? `<div class="qa-msg user"><span class="qa-role">USER</span><div class="prose">${renderMarkdown(r.user)}</div></div>` : ""}
                <div class="qa-msg assistant"><span class="qa-role">ASTRA</span><div class="prose">${renderMarkdown(r.assistant)}</div></div>
              </div>`
              )
              .join("")}
          </div>`;
      } else if (activeTab === "task") {
        body.innerHTML = `<div class="prose">${renderMarkdown(c.task_md)}</div>`;
      } else if (activeTab.startsWith("report_")) {
        body.innerHTML = `<div class="prose">${renderMarkdown(c.reports[Number(activeTab.split("_")[1])].markdown)}</div>`;
      } else if (activeTab === "code") {
        body.innerHTML = `
          ${
            c.repro_cmd
              ? `<div style="margin-bottom:18px">
                  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
                    <div class="sidebar-label">${esc(t("repro_cmd"))}</div>
                    <button class="s-btn" id="copy-repro-btn" type="button">${esc(t("copy_cmd"))}</button>
                  </div>
                  <pre class="prose" style="background:#12141a;color:#6eb8ff;padding:12px 16px;border-radius:10px;margin:0;font-family:var(--font-mono);font-size:13px">${esc(c.repro_cmd)}</pre>
                </div>`
              : ""
          }
          ${
            c.downloads.length
              ? `<div class="sidebar-label" style="margin-bottom:8px">${esc(t("dl_files"))}</div>
                 <div class="dl-grid">
                   ${c.downloads.map((d) => `<a class="dl-pill" href="${d.src}" download><span>↓ ${esc(d.name)}</span><small>${d.size_kb} KB</small></a>`).join("")}
                 </div>`
              : ""
          }
          ${
            c.code_files.length
              ? `<div class="code-viewer-box">
                  <div class="code-viewer-bar" id="code-file-tabs" style="justify-content:space-between;align-items:center">
                    <div style="display:flex;flex-wrap:wrap;gap:6px">
                      ${c.code_files.map((cf, i) => `<button class="s-btn ${i === 0 ? "active" : ""}" data-cf-idx="${i}" type="button">${esc(cf.name)}</button>`).join("")}
                    </div>
                    <button class="s-btn" id="copy-code-btn" type="button">${esc(t("copy_code"))}</button>
                  </div>
                  <pre class="code-viewer-pre" id="code-viewer-pre">正在加载源码…</pre>
                </div>`
              : ""
          }
        `;
        const bindCopy = (btn, getText) => {
          if (!btn) return;
          btn.addEventListener("click", async () => {
            try {
              await navigator.clipboard.writeText(getText());
              const orig = btn.textContent;
              btn.textContent = t("copied");
              btn.classList.add("active");
              setTimeout(() => { btn.textContent = orig; btn.classList.remove("active"); }, 1500);
            } catch (_) {}
          });
        };
        bindCopy($("#copy-repro-btn", body), () => c.repro_cmd || "");
        if (c.code_files.length) {
          let activeCodeText = "";
          const loadCode = async (i) => {
            const cf = c.code_files[i];
            $$("#code-file-tabs [data-cf-idx]", body).forEach((b, bi) => b.classList.toggle("active", bi === i));
            const pre = $("#code-viewer-pre", body);
            let txt = STATE.codeCache[cf.src];
            if (!txt) { const res = await fetch(cf.src); txt = await res.text(); STATE.codeCache[cf.src] = txt; }
            activeCodeText = txt;
            pre.textContent = txt.length > 48000 ? txt.slice(0, 48000) + "\n\n// ... 文件较长，请点击上方按钮下载完整源码 ..." : txt;
          };
          $$("#code-file-tabs [data-cf-idx]", body).forEach((b) => b.addEventListener("click", () => loadCode(Number(b.dataset.cfIdx))));
          bindCopy($("#copy-code-btn", body), () => activeCodeText);
          loadCode(0);
        }
      }
    }

    mount.innerHTML = `
      <div class="folder-tab-bar" id="doc-tabs-bar">
        ${tabs.map((t) => `<button class="folder-tab ${t.id === activeTab ? "active" : ""}" data-doc-tab="${t.id}" type="button">${esc(t.label)}</button>`).join("")}
      </div>
      <div class="doc-pane" id="doc-pane-body"></div>
    `;

    function activate(tabId) {
      if (!tabs.some((t) => t.id === tabId)) return;
      activeTab = tabId;
      $$(".folder-tab", mount).forEach((b) => b.classList.toggle("active", b.dataset.docTab === tabId));
      renderTabBody();
    }

    $$(".folder-tab", mount).forEach((btn) => {
      btn.addEventListener("click", () => activate(btn.dataset.docTab));
    });
    renderTabBody();
    return { activate };
  }

  /* ==================== Utilities & Router ==================== */
  async function loadJsonCached(url, cache) {
    if (cache[url]) return cache[url];
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} loading ${url}`);
    const data = await res.json();
    cache[url] = data;
    return data;
  }

  async function loadCaseDetail(caseId) {
    if (STATE.caseCache[caseId]) return STATE.caseCache[caseId];
    const res = await fetch(`data/case_${caseId}.json`);
    if (!res.ok) throw new Error(`HTTP ${res.status} loading case_${caseId}.json`);
    const data = await res.json();
    STATE.caseCache[caseId] = data;
    return data;
  }

  function prefetchCase(caseId) {
    if (!caseId || STATE.caseCache[caseId]) return;
    loadCaseDetail(caseId).catch(() => {});
  }

  function handleRoute() {
    const hash = window.location.hash || "#/";
    const m = hash.match(/^#\/case\/(\d{2})$/);
    if (m) renderCase(m[1]);
    else renderHome();
  }

  async function boot() {
    initTheme();
    initTopbarControls();
    initLightbox();
    try {
      let res = await fetch("data/index.json");
      if (!res.ok) res = await fetch("data/cases.json");
      STATE.site = await res.json();
      window.addEventListener("hashchange", handleRoute);
      handleRoute();
    } catch (err) {
      $("#app").innerHTML = `
        <div class="container" style="padding:60px 24px">
          <div class="studio-card" style="padding:24px">
            <h3>无法加载评测数据</h3>
            <p>请在目录内运行 <code>python3 serve.py 8765</code> 后通过 <code>http://localhost:8765/</code> 访问。</p>
            <p class="mono" style="font-size:12px;color:var(--amber);margin-top:8px">${esc(err.message)}</p>
          </div>
        </div>`;
    }
  }

  boot();
})();
