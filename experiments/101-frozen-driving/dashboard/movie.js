/* Draw the two independent CARLA runs on one synchronized clock for MP4 export only. */
const canvas = document.createElement("canvas");
canvas.width = 1600;
canvas.height = 900;
const ctx = canvas.getContext("2d");
const white = "#f3f5f6",
  gray = "#adb5c0",
  lime = "#c0f56d",
  green = "#56deb0",
  red = "#ff836a",
  amber = "#f3c56b";
/** Draw one rounded panel in video coordinates. */
function box(x, y, w, h, c, r = 0) {
  ctx.fillStyle = c;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  ctx.fill();
}
/** Label the fixed layout with a consistent baseline and numeric scale. */
function txt(value, x, y, size, color = white, bold = 500, align = "left") {
  ctx.font = bold + " " + size + 'px Arial,"Noto Sans CJK SC",sans-serif';
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.fillText(value, x, y);
}
/** Render the frame and matching pedal receipt, holding the last observation after early termination. */
async function panel(stage, k, j, x) {
  const item = DATA.episodes[stage][k],
    r = item.record;
  const n = Math.min(j, r.steps - 1),
    t = item.ticks[n],
    ended = j >= r.steps;
  const img = new Image();
  img.src = frame(stage, k, n);
  await img.decode();
  box(x, 138, 744, 592, "#1a1e24", 16);
  txt(
    stage === selected ? "Online-1   /   续训后" : "Initial   /   训练前",
    x + 20,
    179,
    24,
    stage === selected ? lime : white,
    650,
  );
  txt(ended ? "末帧定格" : `第 ${n + 1} / ${r.steps} 步`, x + 721, 178, 19, gray, 500, "right");
  ctx.drawImage(img, x, 198, 744, 418.5);
  const grad = ctx.createLinearGradient(0, 480, 0, 617);
  grad.addColorStop(0, "#06070800");
  grad.addColorStop(1, "#060708cb");
  box(x, 480, 744, 137, grad);
  txt("车速  " + fmt(t.speed) + " m/s", x + 22, 585, 29, white, 650);
  if (r.case !== "straight") txt("净距  " + fmt(t.gap) + " m", x + 722, 585, 29, white, 650, "right");
  if (ended || t.collision) {
    const st = status(r),
      c = st === "ok" ? green : st === "bad" ? red : amber;
    const tag = t.collision ? "碰撞 · 回合结束" : r.success ? "通过 · 回合结束" : "未达标 · 回合结束";
    box(x + 20, 219, 224, 46, "#0d1117ed", 7);
    txt(tag, x + 132, 250, 22, c, 650, "center");
  }
  for (const [i, title, color] of [
    [1, "油门", green],
    [2, "制动", red],
  ]) {
    const y = 655 + (i - 1) * 44;
    txt(title, x + 22, y, 20, gray);
    box(x + 90, y - 14, 530, 11, "#3c424b", 6);
    box(x + 90, y - 14, 530 * t.executed[i], 11, color, 6);
    txt(fmt(100 * t.executed[i], 1) + "%", x + 720, y, 21, color, 650, "right");
  }
}
/** Synchronize the starts, retain the real 10 Hz frame sequence, and label the final state. */
async function movie(k, j, number) {
  const [road, kind, distance] = k.split("-"),
    taskName = kind === "straight" ? "直行" : distance + " m 停车";
  const a = DATA.episodes.initial[k],
    b = DATA.episodes[selected][k],
    length = Math.max(a.ticks.length, b.ticks.length);
  box(0, 0, 1600, 900, "#0e1013");
  txt("RTRA-VLA", 48, 54, 26, lime, 800);
  txt("CARLA   /   Town03     ·     0.5× 回放", 1552, 54, 22, gray, 500, "right");
  txt("道路 " + road + "   /   " + taskName, 48, 108, 34, white, 650);
  txt(String(number).padStart(2, "0") + "    /    12", 1552, 108, 24, gray, 600, "right");
  await panel("initial", k, j, 48);
  await panel(selected, k, j, 808);
  box(48, 761, 1504, 6, "#383e47", 4);
  box(48, 761, (1504 * Math.min(j + 1, length)) / length, 6, lime, 4);
  const end = j >= length;
  if (end) {
    for (const [r, x] of [
      [a.record, 48],
      [b.record, 808],
    ]) {
      const desc =
        r.case === "straight"
          ? "前进 " + fmt(r.distance_m) + " m"
          : "前进 " + fmt(r.distance_m) + " m    ·    最终净距 " + fmt(r.final_gap_m) + " m";
      txt(desc, x + 3, 828, 25, white, 550);
    }
  } else {
    txt("同一场景独立驾驶，按起步时刻对齐", 48, 827, 23, gray);
    txt("仿真时间    " + fmt(j * dt, 1) + " s", 1552, 827, 23, white, 500, "right");
  }
  txt("Qwen3-VL-2B-Instruct     /     h32     /     10 Hz", 48, 876, 18, gray);
  txt("油门和制动取自实际执行回执", 1552, 876, 18, gray, 500, "right");
  return canvas.toDataURL("image/jpeg", 0.96).split(",")[1];
}
/** Finish on a side-by-side scorecard using each run's actual held-out results. */
function scorecard() {
  box(0, 0, 1600, 900, "#0e1013");
  txt("RTRA-VLA    /    CARLA  Town03", 116, 116, 27, lime, 700);
  txt("闭环驾驶评测", 116, 214, 57, white, 700);
  txt("12 个独立回合    ·    4 条留出道路    ·    未接管", 116, 275, 26, gray);
  const headers = ["模型阶段", "直行", "16 m 停车", "13 m 停车", "通过", "碰撞"];
  const xs = [156, 540, 770, 1010, 1230, 1400];
  headers.forEach((v, j) => txt(v, xs[j], 390, 26, gray, 500, j ? "center" : "left"));
  for (const [a, s] of ["initial", selected].entries()) {
    const row = S[s].evaluation.results,
      y = 428 + a * 124;
    box(116, y, 1368, 110, a ? "#223027" : "#1a1d22", 14);
    const values = [
      a ? "Online-1" : "训练前",
      ...cases.map((c) => row[c].successes + "/4"),
      totals(s)[1] + "/12",
      totals(s)[2],
    ];
    values.forEach((v, j) => txt(v, xs[j], y + 69, 36, a ? lime : white, 650, j ? "center" : "left"));
  }
  txt("16 m 停车仍有提前停车现象，四次行驶距离均未达到 7 m。", 116, 766, 28, white, 500);
  txt("单种子仿真结果   /   Seed 42   /   EXP 101", 116, 830, 21, gray);
  return canvas.toDataURL("image/jpeg", 0.96).split(",")[1];
}
