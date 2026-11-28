"use strict";
const byId = (id) => document.getElementById(id);
const branches = ["B0", "G3"];
const ink = { B0: "#ccb2ff", G3: "#c4ff74" };
const sampleButtons = Array.from(document.querySelectorAll("[data-sample]"));
const target = [618, 215, 11, 30]; // VisDrone val 6472, annotation 343255, pedestrian.
const state = {
  image: null,
  result: null,
  choice: null,
  busy: false,
  view: { x: 0.5, y: 0.5, z: 1 },
  target: false,
};
const frames = {};
const decimal = (n) => n.toFixed(2).replace(".", ",");
const cutoff = () => Number(byId("threshold").value) / 100;
function visible(name) {
  const cls = Number(byId("category").value);
  return state.result[name].boxes.filter((r) => r.score >= cutoff() && (!cls || r.category_id === cls));
}
function overlap(a, b) {
  const w = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
  return (w * h) / (a[2] * a[3] + b[2] * b[3] - w * h);
}
function status(message, error = false) {
  byId("status").textContent = message;
  byId("status").parentElement.classList.toggle("error", error);
}
function note() {
  if (!state.result) return;
  if (!state.target) {
    status(
      "Nhấn vào ảnh để soi cùng vị trí ở hai khung. Khi phóng, dùng phím mũi tên để di chuyển. Số hộp là số dự đoán qua bộ lọc hiện tại.",
    );
    return;
  }
  const evidence = branches.map((name) => {
    const matches = visible(name).filter((r) => r.category_id === 1 && overlap(r.bbox, target) >= 0.5);
    matches.sort((a, b) => overlap(b.bbox, target) - overlap(a.bbox, target));
    return (
      name +
      (matches.length
        ? " khớp nhãn (IoU " +
          decimal(overlap(matches[0].bbox, target)) +
          ", điểm " +
          decimal(matches[0].score) +
          ")"
        : " chưa có hộp khớp")
    );
  });
  status("Nét đứt trắng là nhãn người đi bộ. Với các hộp đang hiển thị, " + evidence.join(" · ") + ".");
}
function draw(name) {
  const canvas = byId(name),
    ctx = canvas.getContext("2d");
  const bounds = canvas.getBoundingClientRect(),
    w = bounds.width,
    h = bounds.height;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(w * dpr));
  canvas.height = Math.max(1, Math.round(h * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (!state.image || !state.result || !w || !h) return;
  const { width, height } = state.result,
    { x, y, z } = state.view;
  const scale = Math.min(w / width, h / height) * z;
  const ox =
    width * scale <= w
      ? (w - width * scale) / 2
      : Math.max(w - width * scale, Math.min(0, w / 2 - x * width * scale));
  const oy =
    height * scale <= h
      ? (h - height * scale) / 2
      : Math.max(h - height * scale, Math.min(0, h / 2 - y * height * scale));
  frames[name] = { ox, oy, scale };
  ctx.drawImage(state.image, ox, oy, width * scale, height * scale);
  ctx.save();
  ctx.beginPath();
  ctx.rect(ox, oy, width * scale, height * scale);
  ctx.clip();
  const rows = visible(name);
  ctx.font = "bold 11px system-ui";
  for (const row of rows) {
    const [bx, by, bw, bh] = row.bbox;
    const left = ox + bx * scale,
      top = oy + by * scale;
    if (left > w || top > h || left + bw * scale < 0 || top + bh * scale < 0) continue;
    ctx.strokeStyle = "#171c1bbb";
    ctx.lineWidth = 3;
    ctx.strokeRect(left, top, bw * scale, bh * scale);
    ctx.strokeStyle = ink[name];
    ctx.lineWidth = 1.4;
    ctx.strokeRect(left, top, bw * scale, bh * scale);
    if (byId("labels").checked) {
      const label = state.result.classes[row.category_id - 1] + " " + decimal(row.score);
      const yText = Math.max(13, top);
      ctx.fillStyle = "#101515ed";
      ctx.fillRect(left, yText - 13, ctx.measureText(label).width + 5, 13);
      ctx.fillStyle = ink[name];
      ctx.fillText(label, left + 2, yText - 3);
    }
  }
  if (state.target) {
    const [tx, ty, tw, th] = target;
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "white";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(ox + tx * scale, oy + ty * scale, tw * scale, th * scale);
  }
  ctx.restore();
  byId(name + "-count").textContent = rows.length;
  byId(name + "-stats").textContent =
    state.result[name].views + " lượt · " + state.result[name].ms.toLocaleString("vi-VN") + " ms";
}
function render() {
  branches.forEach(draw);
  byId("confidence").textContent = decimal(cutoff());
  note();
}
function setBusy(busy) {
  state.busy = busy;
  for (const button of [...sampleButtons, byId("upload"), byId("retry")]) button.disabled = busy;
  for (const id of ["threshold", "category", "labels", "zoom"]) byId(id).disabled = busy || !state.result;
  byId("focus").hidden = state.choice?.id !== "6472";
  byId("focus").disabled = busy || !state.result;
  document.querySelector(".panels").setAttribute("aria-busy", String(busy));
}
async function compare(choice) {
  if (state.busy) return;
  state.choice = choice;
  state.result = null;
  state.image = null;
  state.target = false;
  state.view = { x: 0.5, y: 0.5, z: 1 };
  byId("zoom").value = "1";
  byId("category").value = "0";
  byId("filename").textContent = choice.title;
  byId("size").textContent = "";
  byId("retry").hidden = true;
  sampleButtons.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.sample === choice.id)));
  for (const name of branches) {
    byId(name + "-count").textContent = "—";
    byId(name + "-stats").textContent = "";
    draw(name);
  }
  setBusy(true);
  status("Đang chạy RF-DETR toàn ảnh và SGC + chia vùng…");
  let url;
  try {
    let blob = choice.file;
    if (!blob) {
      const source = await fetch("/static/samples/" + choice.id + ".jpg");
      if (!source.ok) throw Error("Không đọc được ảnh mẫu.");
      blob = await source.blob();
    }
    if (blob.size > 12 * 1024 * 1024) throw Error("Chọn ảnh có dung lượng tối đa 12 MiB.");
    const response = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: blob,
    });
    if (!response.ok)
      throw Error(response.status === 413 ? "Chọn ảnh có dung lượng tối đa 12 MiB." : await response.text());
    const result = await response.json();
    const image = new Image();
    url = URL.createObjectURL(blob);
    image.src = url;
    await image.decode();
    if (image.naturalWidth !== result.width || image.naturalHeight !== result.height)
      throw Error("Trình duyệt và máy chủ đọc hướng ảnh khác nhau. Hãy lưu lại ảnh rồi tải lên.");
    state.image = image;
    state.result = result;
    const select = byId("category");
    if (select.options.length === 1) result.classes.forEach((cls, i) => select.add(new Option(cls, i + 1)));
    byId("size").textContent = result.width + " × " + result.height + " px";
    render();
  } catch (err) {
    status("Chưa so sánh được. " + err.message, true);
    byId("retry").hidden = false;
  } finally {
    if (url) URL.revokeObjectURL(url);
    setBusy(false);
  }
}
function selectSample(b) {
  compare({
    id: b.dataset.sample,
    title: b.querySelector("span").firstChild.textContent + " · " + b.dataset.sample,
  });
}
sampleButtons.forEach((b) => b.addEventListener("click", () => selectSample(b)));
byId("upload").onclick = () => byId("file").click();
byId("file").onchange = (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (file) compare({ file, title: file.name });
};
byId("retry").onclick = () => compare(state.choice);
["threshold", "category", "labels"].forEach((id) => byId(id).addEventListener("input", render));
byId("zoom").onchange = () => {
  state.view.z = Number(byId("zoom").value);
  state.target = false;
  render();
};
byId("focus").onclick = () => {
  state.view = {
    x: (target[0] + target[2] / 2) / state.result.width,
    y: (target[1] + target[3] / 2) / state.result.height,
    z: 8,
  };
  byId("zoom").value = "8";
  byId("category").value = "1";
  state.target = true;
  render();
};
for (const name of branches)
  byId(name).onclick = (e) => {
    if (!state.result) return;
    const { ox, oy, scale } = frames[name],
      rect = e.target.getBoundingClientRect();
    const x = (e.clientX - rect.left - ox) / scale / state.result.width;
    const y = (e.clientY - rect.top - oy) / scale / state.result.height;
    if (x < 0 || x > 1 || y < 0 || y > 1) return;
    const z = state.view.z === 1 ? 4 : state.view.z;
    state.view = { x, y, z };
    state.target = false;
    byId("zoom").value = String(z);
    render();
  };
for (const name of branches)
  byId(name).onkeydown = (e) => {
    if (!state.result) return;
    const step = 0.25 / state.view.z;
    const moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    if (!moves[e.key] || state.view.z === 1) return;
    e.preventDefault();
    const [dx, dy] = moves[e.key];
    state.view.x = Math.max(0, Math.min(1, state.view.x + dx));
    state.view.y = Math.max(0, Math.min(1, state.view.y + dy));
    state.target = false;
    render();
  };
new ResizeObserver(() => branches.forEach(draw)).observe(document.querySelector(".panels"));
document.querySelector('nav a[href="#study"]').onclick = () => {
  byId("study").open = true;
};
if (location.hash === "#study") byId("study").open = true;
selectSample(sampleButtons[0]);
