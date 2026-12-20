/* Replay only archived observations. Expert and autonomous tracks keep separate time axes. */
"use strict";
const $ = (id) => document.getElementById(id);
const paths = {
  camera: "M3 5h12v14H3z M15 10l6-4v12l-6-4z",
  grid: "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
  graph: "M3 3v18h18 M7 14l4-5 4 3 6-8",
  layers: "M3 7l9-5 9 5-9 5z M3 12l9 5 9-5 M3 17l9 5 9-5",
  pin: "M20 10q0 5-8 12Q4 15 4 10a8 8 0 1 1 16 0 M15 10a3 3 0 1 0-6 0 3 3 0 0 0 6 0",
  signal: "M2 12h5l3-9 4 18 3-9h5",
  info: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M12 11v6 M12 7v.2",
  export: "M12 3v12 M7 10l5 5 5-5 M3 15v5h18v-5",
  prev: "M5 5v14 M19 5 9 12l10 7z",
  next: "M19 5v14 M5 5l10 7-10 7z",
  play: "M6 3.5 20 12 6 20.5z",
  pause: "M6 5h3v14H6z M15 5h3v14h-3z",
  loop: "M3 11V9a3 3 0 0 1 3-3h14l-3-3m3 3-3 3 M21 13v2a3 3 0 0 1-3 3H4l3 3m-3-3 3-3",
  full: "M4 9V4h5 M15 4h5v5 M4 15v5h5 M15 20h5v-5",
  ok: "M5 12l5 5L20 7",
  bad: "M6 6l12 12M6 18 18 6",
  warn: "M12 5v9m0 4v1",
  road: "M7 3 3 21 M17 3l4 18 M12 3v3m0 4v4m0 4v3",
  text: "M4 5h16v12H9l-5 4z M8 9h8 M8 13h5",
  target: "M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0M12 1v5m0 12v5M1 12h5m12 0h5",
  star: "M12 2l3 7 7 3-7 3-3 7-3-7-7-3 7-3z",
};
/** Draw compact local vector icons without any network dependencies. */
function icon(id, size = 18) {
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true" fill="${["play", "pause", "star"].includes(id) ? "currentColor" : "none"}" stroke="currentColor" stroke-width="${["bad", "ok", "warn"].includes(id) ? 2.7 : 1.8}" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[id]}"/></svg>`;
}
const stages = ["initial", "joint", "online-1", "online-2"],
  labels = ["训练前", "Joint", "Online-1", "Online-2"];
const cases = ["straight", "stop-16", "stop-13"],
  caseText = ["直行", "16 m 停车", "13 m 停车"];
const tabs = ["仿真回放", "评测总览", "专家对照", "训练分析"],
  icons = ["camera", "grid", "layers", "graph"];
const C = DATA.config.simulation.course,
  S = DATA.metrics.stages,
  selected = DATA.metrics.selected,
  dt = DATA.config.simulation.dt;
const colors = ["var(--gas)", "var(--brake)", "var(--blue)", "var(--accent)"];
let page = 0,
  stage = selected,
  scene = 74,
  task = 2,
  i = 12,
  running = false,
  looping = true,
  timer = 0,
  ep,
  images = [],
  graphWidth = 680;
/** Format values and remove negative zero from near-stationary speeds. */
function fmt(n, p = 2) {
  return n == null ? "—" : Number(Math.abs(n) < 0.5 * 10 ** -p ? 0 : n).toFixed(p);
}
/** Derive clip identifiers from the same road and lesson across independent resets. */
function key() {
  return scene + "-" + cases[task];
}
/** Select the correct stream for expert or autonomous observations. */
function source() {
  return page === 2 ? "expert" : stage;
}
/** Format a checkpoint name consistently in tables and controls. */
function label(s) {
  return labels[stages.indexOf(s)];
}
/** Expose only validated, embedded frame bytes. */
function frame(s, k, j) {
  return "data:image/webp;base64," + FRAMES[s + "/" + k][j];
}
/** Count a completed course using recorded outcomes. */
function totals(s) {
  const r = Object.values(S[s].evaluation.results);
  return ["episodes", "successes", "collisions", "departures"].map((k) => r.reduce((a, b) => a + b[k], 0));
}
/** Distinguish a collision from a clean but unsuccessful drive. */
function status(r) {
  return r.success ? "ok" : r.collision ? "bad" : "warn";
}
const words = { ok: "通过", bad: "碰撞", warn: "未达标" };
/** Present the actual scoring criteria for one recorded episode. */
function reasons(record, ticks, idx) {
  if (record.collision) return ["发生碰撞"];
  if (record.offroad) return ["驶出道路"];
  const reasons = [],
    lesson = C.lessons[idx];
  if (ticks.length !== lesson.horizon) reasons.push("回合提前结束");
  if (record.distance_m < lesson.min_distance_m)
    reasons.push(`前进 ${fmt(record.distance_m)} m，未达到 ${lesson.min_distance_m} m`);
  if (record.peak_speed_mps > C.max_speed_mps) reasons.push("峰值速度超过 " + C.max_speed_mps + " m/s");
  if (record.mean_offset_m > C.max_mean_offset_m) reasons.push("平均横向偏移超限");
  if (idx > 0) {
    if (record.min_gap_m < 1) reasons.push("最小净距低于 1 m");
    if (ticks.slice(-5).some((t) => t.clearance > 4)) reasons.push("末 5 步净距超出 4 m");
    if (ticks.slice(-5).some((t) => Math.abs(t.after) > 0.5)) reasons.push("末 5 步未停稳");
  } else if (record.final_speed_mps < C.target_mps / 2)
    reasons.push("结束车速低于 " + fmt(C.target_mps / 2, 1) + " m/s");
  return reasons;
}
/** Build the navigation shell and bind keyboard, mouse and touch controls. */
function init() {
  $("nav").innerHTML = tabs
    .map((t, n) => `<button data-page="${n}">${icon(icons[n], 17)}${t}</button>`)
    .join("");
  $("stageTabs").innerHTML = stages
    .map(
      (s) =>
        `<button data-stage="${s}" title="${s === selected ? "训练道路选中" : "切换检查点"}">${s === selected ? icon("star", 13) : ""}${label(s)}</button>`,
    )
    .join("");
  $("location").innerHTML = icon("pin", 16) + "Town03";
  $("about").innerHTML = icon("info", 19);
  $("close").innerHTML = icon("bad");
  $("export").innerHTML = icon("export", 16) + "导出 CSV";
  for (const id of ["prev", "next", "full", "loop"]) $(id).innerHTML = icon(id, 18);
  $("loop").classList.add("active");
  $("loop").setAttribute("aria-pressed", "true");
  document.addEventListener("click", route);
  $("scrub").oninput = () => seek(Number($("scrub").value));
  $("rate").onchange = () => {
    if (running) start();
  };
  $("picture").onclick = $("play").onclick = toggle;
  $("prev").onclick = () => seek(i - 1);
  $("next").onclick = () => seek(i + 1);
  $("loop").onclick = () => {
    looping = !looping;
    $("loop").classList.toggle("active", looping);
    $("loop").setAttribute("aria-pressed", String(looping));
  };
  $("full").onclick = fullscreen;
  $("about").onclick = () => {
    stop();
    $("info").showModal();
  };
  $("close").onclick = () => $("info").close();
  $("export").onclick = exportCSV;
  $("signal").onpointerdown = (e) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    chartSeek(e);
  };
  $("signal").onpointermove = (e) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) chartSeek(e);
  };
  document.addEventListener("keydown", shortcut);
  window.addEventListener("resize", () => {
    if (page % 2 === 0) chart();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  modal();
  render();
}
/** Switch tabs and keep the selected road when changing the model. */
function route(e) {
  const b = e.target.closest("button");
  if (!b) return;
  const d = b.dataset;
  if (d.page !== undefined) {
    page = +d.page;
    render();
    window.scrollTo(0, 0);
  } else if (d.stage) {
    stage = d.stage;
    render();
  } else if (d.scene) {
    scene = +d.scene;
    task = +d.task;
    i = 0;
    render();
    if (innerWidth < 941) $("player").scrollIntoView({ block: "center" });
  } else if (d.inspect) {
    stage = d.inspect;
    page = 0;
    render();
    window.scrollTo(0, 0);
  } else if (d.jump !== undefined) seek(+d.jump);
}
/** Keep native control shortcuts available when a form element is focused. */
function shortcut(e) {
  if ($("info").open || page % 2 === 1) return;
  if (e.key === "Escape") $("player").classList.remove("expanded");
  if (e.target.matches("input,select") || e.altKey || e.ctrlKey || e.metaKey) return;
  if (e.code === "Space" && !e.target.matches("button")) {
    e.preventDefault();
    toggle();
  }
  if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
    e.preventDefault();
    seek(i + (e.key === "ArrowRight" ? 1 : -1));
  }
}
/** Use native fullscreen when supported, otherwise expand within the browser. */
async function fullscreen() {
  const p = $("player");
  if (document.fullscreenElement) return document.exitFullscreen();
  if (p.classList.contains("expanded")) {
    p.classList.remove("expanded");
    return;
  }
  try {
    await p.requestFullscreen();
  } catch {
    p.classList.add("expanded");
  }
}
/** Refresh the active view without seeking an unrelated trajectory by timestamp. */
function render() {
  stop();
  $("heading").textContent = ["闭环仿真回放", "评测总览", "专家轨迹对照", "训练分析"][page];
  document.querySelectorAll("[data-page]").forEach((b) => b.classList.toggle("on", +b.dataset.page === page));
  document.querySelectorAll("[data-stage]").forEach((b) => {
    b.classList.toggle("on", b.dataset.stage === stage);
    b.setAttribute("aria-pressed", String(b.dataset.stage === stage));
  });
  $("stageTabs").hidden = page === 3;
  $("replay").hidden = page % 2 !== 0;
  $("training").hidden = page !== 3;
  $("overview").hidden = page !== 1;
  $("expertGrid").hidden = page !== 2;
  if (page === 1) return overview();
  if (page === 3) return training();
  ep = DATA.episodes[source()][key()];
  i = Math.min(i, ep.ticks.length - 1);
  images = ep.ticks.map((t, j) => {
    const img = new Image();
    img.src = frame(source(), key(), j);
    return img;
  });
  $("scrub").max = ep.ticks.length - 1;
  $("sceneTag").innerHTML =
    icon("camera", 16) + (page === 2 ? "专家" : "前视") + "　/　" + scene + " · " + caseText[task];
  $("signalTitle").innerHTML = icon("signal", 19) + (page === 2 ? "踏板对照" : "控制信号");
  $("keys").innerHTML = (page === 2 ? ["模型净油门", "专家净油门"] : ["油门", "制动", "车速"])
    .map((s, j) => `<span><i style="--c:${colors[page === 2 && j === 1 ? 2 : j]}"></i>${s}</span>`)
    .join("");
  library();
  outcome();
  paint();
}
/** Display twelve actual camera thumbnails with a separate result for each reset. */
function library() {
  const expert = page === 2;
  let html = `<div class="cardhead"><h2>${icon("grid", 17)}场景选择</h2><span class="count">${expert ? "304 帧" : `<b>${totals(stage)[1]}</b> / 12 通过`}</span></div><div class="matrix"><span>道路</span>${caseText.map((t) => `<span>${t}</span>`).join("")}`;
  for (const road of DATA.routes) {
    html += `<span class="route">${road}</span>`;
    cases.forEach((c, j) => {
      const k = road + "-" + c,
        clip = DATA.episodes[source()][k],
        flag = expert ? "" : status(clip.record),
        name = road + " · " + caseText[j] + " " + (words[flag] || "专家录像");
      html += `<button class="thumb ${k === key() ? "on" : ""}" aria-pressed="${k === key()}" data-scene="${road}" data-task="${j}" title="${name}" aria-label="${name}"><img src="${frame(source(), k, Math.floor(clip.ticks.length * (j === 2 ? 0.74 : 0.48)))}" alt="">${expert ? "" : `<i class="${flag}">${icon(flag, 13)}</i>`}</button>`;
    });
  }
  $("library").innerHTML =
    html +
    "</div>" +
    (expert
      ? ""
      : `<div class="legend">${["ok", "warn", "bad"].map((s, j) => `<span><i style="--c:var(--${["gas", "amber", "brake"][j]})"></i>${words[s]}</span>`).join("")}</div>`);
}
/** Present final episode outcomes independently from the selected pre-action frame. */
function outcome() {
  if (page === 2) {
    $("outcome").innerHTML =
      `<div class="cardhead"><h2>${icon("layers")}片段动作误差</h2><span class="tag">${ep.ticks.length} 帧</span></div><div class="modelGrid">${stages.map((s) => `<div class="${s === stage ? "on" : ""}"><small>${label(s)}</small><div class="measure">${fmt(S[s].matched.by_clip[key()], 5)}</div></div>`).join("")}</div><p class="note">片段归一化 MAE，越低越好。专家实际驾驶，四个阶段的预测都未执行。</p>`;
    return;
  }
  const r = ep.record,
    why = reasons(r, ep.ticks, task),
    flag = status(r);
  const items = [
    ["行驶距离", r.distance_m, "m"],
    task ? ["最终净距", r.final_gap_m, "m"] : ["结束车速", r.final_speed_mps, "m/s"],
    ["峰值车速", r.peak_speed_mps, "m/s"],
  ];
  const note = why.length
    ? why.join("，") + "。"
    : task
      ? "末 5 步已停稳，净距均在 1–4 m 内。"
      : "通过直行距离、车速和车道位置检查。";
  $("outcome").innerHTML =
    `<div class="cardhead"><h2>${icon("target")}回合结果</h2><span class="badge ${flag}">${icon(flag, 14)}${words[flag]}</span></div><div class="summary">${items.map(([a, v, u]) => `<div><small>${a}</small><b>${fmt(v)}</b> <span>${u}</span></div>`).join("")}</div><div class="note">${note}</div>`;
}
/** Stop the clock before scrubbing and enforce episode bounds. */
function seek(n) {
  stop();
  i = Math.max(0, Math.min(ep.ticks.length - 1, n));
  paint();
}
/** Cancel the current playback timer and restore the play affordance. */
function stop() {
  clearTimeout(timer);
  running = false;
  $("play").innerHTML = icon("play");
  $("play").setAttribute("aria-label", "播放");
}
/** Replay observations at their recorded cadence, scaled by the selected rate. */
function start() {
  stop();
  running = true;
  $("play").innerHTML = icon("pause");
  $("play").setAttribute("aria-label", "暂停");
  const period = (1000 * dt) / Number($("rate").value);
  let deadline = performance.now() + period;
  /** Advance one original frame at a time without generating synthetic observations. */
  function tick() {
    if (!running) return;
    if (i === ep.ticks.length - 1 && !looping) {
      stop();
      return;
    }
    i = (i + 1) % ep.ticks.length;
    paint();
    deadline += period;
    timer = setTimeout(tick, Math.max(0, deadline - performance.now()));
  }
  timer = setTimeout(tick, period);
}
/** Resume at the selected frame, or restart a completed clip. */
function toggle() {
  if (running) return stop();
  if (i === ep.ticks.length - 1) {
    i = 0;
    paint();
  }
  start();
}
/** Format the player clock in tenths of a simulation second. */
function clock(n) {
  return "0:0" + fmt(n * dt, 1);
}
/** Draw a bounded pedal fill or a signed steering bar. */
function meter(name, v, color, steer = false) {
  return `<div><div class="meterHead">${name}<b>${steer ? fmt(v, 4) : fmt(100 * v, 1) + "%"}</b></div><div class="track ${steer ? "steering" : ""}"><i style="--c:${color};width:${Math.abs(v) * (steer ? 50 : 100)}%;margin-left:${steer ? Math.min(50, 50 + v * 50) : 0}%"></i></div></div>`;
}
/** Synchronize the image, telemetry, quoted text and cursor to one pre-action observation. */
function paint() {
  const t = ep.ticks[i],
    n = ep.ticks.length,
    pred = page === 2 ? t.models[stage] : t,
    a = page === 2 ? pred.action : t.executed;
  $("camera").src = images[i].src;
  $("speed").textContent = fmt(t.speed);
  $("gap").textContent = fmt(t.gap);
  $("gapHud").hidden = !task;
  $("hit").hidden = !t.collision;
  $("frameTag").textContent = "FRAME  " + String(i + 1).padStart(2, "0") + " / " + n;
  $("time").innerHTML = clock(i) + " <span>/ " + clock(n) + "</span>";
  $("scrub").value = i;
  $("scrub").style.setProperty("--pos", (100 * i) / (n - 1) + "%");
  $("prev").disabled = i === 0;
  $("next").disabled = i === n - 1;
  $("gauges").innerHTML =
    meter("油门", a[1], colors[0]) + meter("制动", a[2], colors[1]) + meter("转向", a[0], colors[2], true);
  $("answer").innerHTML =
    `<div class="cardhead"><h2>${icon("text")}模型输出</h2><span class="tag">Qwen3-VL · 32 tokens</span></div><p></p><div class="note">${label(stage)}　·　仿真帧 #${t.frame}　·　${page === 2 ? "动作预测" : "实际执行"}</div>`;
  $("answer").querySelector("p").textContent = pred.text;
  if (page === 2) expertDetail(t);
  chart();
}

/** Convert horizontal chart position to the nearest recorded step. */
function chartSeek(e) {
  const b = $("signal").getBoundingClientRect();
  seek(
    Math.round(
      ((((e.clientX - b.left) * graphWidth) / b.width - 37) / (graphWidth - 81)) * (ep.ticks.length - 1),
    ),
  );
}
/** Render one line per pedal plus speed, or two comparable net pedal curves. */
function chart() {
  const expert = page === 2,
    rows = ep.ticks,
    w = (graphWidth = Math.max(460, $("signal").clientWidth)),
    h = 113;
  const X = (j) => 37 + (j * (w - 81)) / (rows.length - 1),
    Y = (v) => 9 + (1 - v) * h;
  const series = expert
    ? [
        (t) => {
          const a = t.models[stage].action;
          return (1 + a[1] - a[2]) / 2;
        },
        (t) => (1 + t.expert[1] - t.expert[2]) / 2,
      ]
    : [(t) => t.executed[1], (t) => t.executed[2], (t) => Math.max(0, t.speed / 10)];
  let body = "";
  for (const v of [0, 0.5, 1]) {
    body += `<line x1="37" x2="${w - 44}" y1="${Y(v)}" y2="${Y(v)}" stroke="#373d45" stroke-dasharray="3 4"/><text x="0" y="${Y(v) + 4}">${expert ? 2 * v - 1 : v * 100 + "%"}</text>`;
    if (!expert)
      body += `<text x="${w - 37}" y="${Y(v) + 4}">${v === 1 ? "10 m/s" : v === 0.5 ? "5" : "0"}</text>`;
  }
  for (let j = 0; j < rows.length; j += 5)
    body += `<text text-anchor="middle" x="${X(j)}" y="145">${fmt(j * dt, 1)}s</text>`;
  body += `<path stroke="#c8cfd8" stroke-dasharray="3 3" d="M${X(i)} 3v125"/>`;
  let dots = "";
  series.forEach((f, j) => {
    const points = rows.map((t, k) => X(k) + "," + Y(f(t))).join(" "),
      c = colors[expert && j === 1 ? 2 : j];
    body += `<polyline fill="none" stroke="${c}" stroke-width="2.2" stroke-linejoin="round" points="${points}"/>`;
    dots += `<circle cx="${X(i)}" cy="${Y(f(rows[i]))}" r="4.5" stroke="#171a1f" stroke-width="1.5" fill="${c}"/>`;
  });
  $("signal").innerHTML =
    `<svg role="img" aria-label="可拖动的逐帧时间曲线" viewBox="0 0 ${w} 153">${body + dots}</svg>`;
}
/** Compare four proposals on a shared expert observation with unmodified model text. */
function expertDetail(t) {
  const onset = ep.ticks.findIndex((t) => t.expert[2] > 0.05);
  $("expertGrid").innerHTML =
    `<div class="cardhead"><h2>同一观测下的动作与原文</h2>${onset < 0 ? "" : `<button class="outline" data-jump="${onset}">跳到专家首次制动</button>`}</div>
 <p class="muted">专家动作　油门 ${fmt(t.expert[1], 3)}　制动 ${fmt(t.expert[2], 3)}　转向 ${fmt(t.expert[0], 4)}　·　净油门 = 油门 − 制动</p>
 <div class="modelGrid" style="margin-top:15px">${stages.map((s) => `<div class="${s === stage ? "on" : ""}"><h3>${label(s)}</h3><div class="measure">油门 ${fmt(t.models[s].action[1], 3)}　制动 ${fmt(t.models[s].action[2], 3)}</div><div class="modelText"></div></div>`).join("")}</div>`;
  document.querySelectorAll(".modelText").forEach((p, j) => (p.textContent = t.models[stages[j]].text));
}
/** Format a labeled, unit-aware summary figure. */
function metric(k, v, small) {
  return `<div class="metric"><div class="metricLabel">${k}</div><div class="big">${v}</div><small>${small}</small></div>`;
}
/** Draw comparable horizontal bars within a numeric table column. */
function bar(v, max, s, c) {
  return `<div class="cell"><div class="track"><i style="--c:${c};width:${(v * 100) / max}%"></i></div><b>${s}</b></div>`;
}
/** Wrap a scrollable table with labeled columns. */
function table(cols, body) {
  return `<div class="tableWrap"><table><thead><tr>${cols.map((x) => `<th>${x}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table></div>`;
}
/** Explain parking performance from this stage's own four runs. */
function parkingSummary(idx) {
  const group = S[stage].evaluation.results[cases[idx]];
  const rows = group.records,
    limit = C.lessons[idx].min_distance_m;
  const short = rows.filter((r) => r.distance_m < limit).length;
  const color = group.collisions ? "brake" : group.successes === rows.length ? "accent" : "amber";
  const gaps = rows.map((r) => r.final_gap_m),
    distances = rows.map((r) => r.distance_m);
  const note = group.collisions
    ? `发生碰撞 ${group.collisions} 次。`
    : short
      ? `其中 ${short} 次未达到 ${limit} m 的最低行驶距离。`
      : `最终净距 ${fmt(Math.min(...gaps))}–${fmt(Math.max(...gaps))} m。`;
  return `<section class="card"><h3>${caseText[idx]}　<span style="color:var(--${color})">${group.successes} / ${rows.length}</span></h3><p>${label(stage)} 行驶 ${fmt(Math.min(...distances))}–${fmt(Math.max(...distances))} m。${note}</p></section>`;
}
/** Render summary comparisons using the archived selection, never ranking on held-out data. */
function overview() {
  const [n, p, c, o] = totals(stage),
    m = S[stage].matched,
    b = m.moving_brake;
  const stagesHTML = stages
    .map((s) => {
      const [n, p, c] = totals(s),
        q = S[s].matched;
      return `<tr class="${s === stage ? "selected" : ""}"><td>${label(s)} ${s === selected ? "★" : ""}</td><td>${bar(p, n, p + "/" + n, colors[0])}</td>${cases.map((k) => `<td>${S[s].evaluation.results[k].successes}/4</td>`).join("")}<td>${c}</td><td>${bar(q.normalized_mae, 0.15, fmt(q.normalized_mae, 5), colors[2])}</td><td>${q.moving_brake.net_brake}/76</td><td><button data-inspect="${s}">回放 ↗</button></td></tr>`;
    })
    .join("");
  const records = Object.values(DATA.episodes[stage])
    .map(({ record: r, ticks }) => {
      const idx = cases.indexOf(r.case),
        flag = status(r),
        why = reasons(r, ticks, idx);
      const k = ticks.findIndex((t) => t.executed[2] > t.executed[1]);
      return `<tr><td>${r.scene} · ${caseText[idx]}</td><td style="color:var(--${flag === "ok" ? "gas" : flag === "warn" ? "amber" : "brake"})">${words[flag]}</td><td>${k < 0 ? "—" : k + 1}</td><td>${fmt(r.distance_m)}</td><td>${fmt(r.final_gap_m)}</td><td>${fmt(r.peak_speed_mps)}</td><td style="white-space:normal;min-width:155px">${why.join("，") || "—"}</td></tr>`;
    })
    .join("");
  $("overview").innerHTML = `<div class="sections"><div class="metrics">
 ${metric("闭环通过", p + " <em>/ " + n + "</em>", label(stage) + " · " + fmt((p / n) * 100, 1) + "%")}
 ${metric("碰撞回合", c, "离道 " + o + " 次 · 无接管")}
 ${metric("专家回放 MAE", fmt(m.normalized_mae, 5), "12 段等权 · 越低越好")}
 ${metric("跟随专家制动", b.net_brake + " <em>/ " + b.frames + "</em>", "专家制动时模型制动高于油门")}
 </div><section class="card"><div class="cardhead"><h2>四阶段对照</h2><span class="best">★ 训练路选中 Online-1</span></div>
 ${table(["阶段", "闭环通过", "直行", "16 m 停车", "13 m 停车", "碰撞", "回放 MAE", "跟随制动", "查看"], stagesHTML)}
 <p class="note">同一批专家回放共 304 帧。自主驾驶每次独立重置，轨迹可不同。场景通过数按回合计，整关还要求 4 次中至少通过 3 次且无碰撞、无离道。</p></section>
 <div class="cards2">${parkingSummary(2)}${parkingSummary(1)}</div>
 <section class="card"><div class="cardhead"><h2>${label(stage)} · 12 个回合</h2><small>净距按车辆边缘计算</small></div>${table(["场景", "结果", "首次制动步", "行驶 m", "最终净距 m", "峰值 m/s", "未通过原因"], records)}
 <p class="note">首次制动步指实际制动首次大于油门。停车需全程净距 ≥ 1 m，最后 5 步净距均 ≤ 4 m 且速度绝对值 ≤ 0.5 m/s。所有场景峰值车速 ≤ 6.5 m/s，平均横向偏移 ≤ 0.35 m。</p></section></div>`;
}
/** Separate training-pool errors from autonomous evaluation and earlier prompt experiments. */
function training() {
  const rows = stages
    .slice(1)
    .map((s) => {
      const a = S[s],
        f = a.fit;
      return `<tr><td>${label(s)}</td><td>${f.updates}</td><td>${f.samples}</td><td>${bar(f.start.normalized_mae, 0.2, fmt(f.start.normalized_mae, 5), "#76879b")}</td><td>${bar(f.end.normalized_mae, 0.2, fmt(f.end.normalized_mae, 5), colors[0])}</td><td>${f.weighted_brake_draws} / ${8 * f.updates}</td><td>${a.rank[1]}/6</td></tr>`;
    })
    .join("");
  const hist = DATA.history
    .map(
      (a) =>
        `<tr title="${a.run}"><td>${a.label}</td><td>${bar(a.passes, 12, a.passes + "/12", colors[0])}</td><td>${a.collisions}</td><td>${bar(a.mae, 0.35, fmt(a.mae, 5), colors[2])}</td><td>${bar(a.repeated, a.pairs, a.repeated + "/" + a.pairs, "#c4a4fa")}</td></tr>`,
    )
    .join("");
  $("training").innerHTML = `<div class="sections"><div class="metrics">
 ${metric("参数更新", "528 <em>步</em>", "128 + 200 + 200")}
 ${metric("动作参数", "2.63 <em>M</em>", "Qwen3-VL 主干冻结")}
 ${metric("读出位置", "h32", "每步生成 32 个 token")}
 ${metric("训练耗时", fmt((Date.parse(DATA.end) - Date.parse(DATA.start)) / 60000, 1) + " <em>min</em>", "A100 · 含闭环评估")}
 </div><section class="card"><div class="cardhead"><h2>动作头联合训练</h2><small>历史回答随机隐藏 20% · 制动样本权重 ×2</small></div>
 ${table(["阶段", "更新步", "累计训练帧", "训练前 MAE", "训练后 MAE", "制动抽样数", "训练路通过"], rows)}
 <p class="note">阶段间训练集会随在线采集变化，仅比较各阶段自身的更新前后误差。Online-1 与 Online-2 在训练道路上均通过 5/6，按预设回报排序选中 Online-1。</p></section>
 <section class="card"><div class="cardhead"><h2>前期提示与历史文字实验</h2><small>历史评估 · 训练前的同一份动作权重</small></div>
 ${table(["提示方案", "闭环通过", "碰撞", "回放 MAE", "相邻原文重复"], hist)}
 <p class="note">每次回放均使用 304 帧专家记录。历史的「决策 · 保留历史」与本轮训练前复测使用相同权重，回放 MAE 一致，独立闭环分别为 7/12 和 3/12。先前曾出现持续给油时异常减速，单次通过数存在波动。</p></section>
 <section class="card"><h2>训练中使用的系统提示</h2><pre id="prompt" style="white-space:pre-wrap;line-height:1.75;font:15px/1.75 Arial;color:#c4ccd6"></pre></section></div>`;
  $("prompt").textContent = DATA.config.camera.prompt;
}
/** Download all autonomous outcomes and matched errors without exporting raw images. */
function exportCSV() {
  const out = [
    [
      "阶段",
      "道路",
      "场景",
      "通过",
      "碰撞",
      "离道",
      "步数",
      "行驶距离 m",
      "最终净距 m",
      "峰值车速 m/s",
      "平均偏移 m",
      "专家回放 MAE",
      "首次制动步",
      "运行 ID",
    ],
  ];
  for (const s of stages)
    for (const [k, { record: r, ticks }] of Object.entries(DATA.episodes[s])) {
      const j = ticks.findIndex((t) => t.executed[2] > t.executed[1]);
      out.push([
        s,
        r.scene,
        caseText[cases.indexOf(r.case)],
        +r.success,
        +r.collision,
        +r.offroad,
        r.steps,
        r.distance_m,
        r.final_gap_m,
        r.peak_speed_mps,
        r.mean_offset_m,
        S[s].matched.by_clip[k],
        j < 0 ? "" : j + 1,
        DATA.id,
      ]);
    }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob(["\ufeff", out.map((r) => r.join(",")).join("\r\n")], { type: "text/csv;charset=utf-8" }),
  );
  a.download = "RTRA-VLA-Town03.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
/** Publish run provenance, units and limits of the offline simulator. */
function modal() {
  const details = [
    ["实验", DATA.id],
    ["提交", DATA.sha],
    ["仿真环境", "CARLA " + DATA.env.carla + " · Town03 · 0.1 s / 步"],
    ["前视相机", "512 × 288 · 10 Hz · WebP 转码"],
    ["输入", "当前与历史共最多 8 帧，带符号车速和已执行动作"],
    ["模型", "Qwen3-VL-2B-Instruct · 动作头 h32"],
    ["采样", "温度 0.7 · top-k 20 · top-p 0.8 · 种子 42"],
    ["选中阶段", label(selected) + " · student.pt"],
    ["数据范围", "48 段自主驾驶 + 12 段专家录像，仅限本次仿真。"],
  ];
  $("details").innerHTML =
    details.map(([k, v]) => `<div class="infoRow"><span>${k}</span><span>${v}</span></div>`).join("") +
    `<p class="note">相机显示执行前的观测。碰撞和最终净距按执行后的状态计算。32 个 token 的文字可能在句中截断。13 m 与 16 m 指前车生成点沿道路的距离。10 Hz 为仿真时间，不代表推理速度。</p>
 <p class="note">空格播放或暂停，左右方向键逐帧查看。拖动曲线可定位到某一步。导出 CSV 包含四个阶段的 48 条闭环评测记录。</p>`;
}
init();
