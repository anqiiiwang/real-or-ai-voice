// "Can you tell?" listening game, shown inside <section id="game"></section> on index.html.
// Voices without music come from data/demo.js (make_demo.py, public).
// Songs with music come from data/live.js (score_song.py). live.js and docs/live/ are NOT on GitHub
// (copyright), so the songs only appear when the page is opened from your own laptop.
document.addEventListener("DOMContentLoaded", function () {
  const box = document.getElementById("game");
  if (!box) return;

  const css = document.createElement("style");
  css.textContent = `
    #game .g-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-top: 14px; }
    #game .g-clip { border: 1px solid #d9d9d9; border-radius: 10px; padding: 14px 16px; }
    #game .g-clip.ok { border-color: #1f7a3a; } #game .g-clip.bad { border-color: #b3261e; }
    #game .g-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
    #game .g-num { font-size: 21px; font-weight: 700; }
    #game .g-kind { font-size: 15px; color: #555; font-style: italic; }
    #game audio { width: 100%; height: 36px; }
    #game .g-pick { display: flex; gap: 10px; margin-top: 10px; }
    #game .g-pick button { flex: 1; font: inherit; font-size: 19px; font-weight: 700; padding: 7px 0; border-radius: 8px;
      border: 2px solid #111; background: #fff; color: #111; cursor: pointer; }
    #game .g-pick button.on { background: #111; color: #fff; }
    #game .g-pick button:disabled { cursor: default; } #game .g-pick button:disabled:not(.on) { opacity: .3; }
    #game .g-ans { margin-top: 10px; padding-top: 8px; border-top: 1px solid #d9d9d9; font-size: 16px; text-align: left; }
    #game .g-truth { font-size: 19px; font-weight: 700; }
    #game .g-truth.ok::after { content: "  ✓ you got it"; color: #1f7a3a; font-size: 15px; }
    #game .g-truth.bad::after { content: "  ✗ wrong"; color: #b3261e; font-size: 15px; }
    #game .g-muted { color: #555; } #game b.ok { color: #1f7a3a; } #game b.bad { color: #b3261e; }
    #game .g-actions { text-align: center; margin: 22px 0 6px; }
    #game .g-check { font: inherit; font-size: 21px; padding: 9px 38px; border: 0; border-radius: 10px; background: #1a4fa0; color: #fff; cursor: pointer; }
    #game .g-check:disabled { opacity: .35; cursor: default; }
    #game .g-reset { font: inherit; font-size: 16px; background: none; border: 0; color: #1a4fa0; text-decoration: underline; cursor: pointer; margin-left: 12px; }
    #game .g-score td { font-size: 26px; font-weight: 700; text-align: center; } #game .g-score th { text-align: center; }
    @media (max-width: 700px) { #game .g-grid { grid-template-columns: 1fr; } }`;
  document.head.appendChild(css);

  const D = window.DEMO, LIVE = window.LIVE || [];
  const dry = [];
  if (D && D.clips) [["ai", "Original"], ["real", "Original"]].forEach(([kind, label]) => {
    const c = D.clips.find(c => c.kind === kind), r = c && c.rows.find(r => r.label === label);
    if (r) dry.push({ type: "dry", ai: kind === "ai", audio: r.file, sn: r.score_none, tn: D.thr_none, sa: r.score_aug, ta: D.thr_aug });
  });
  const songs = LIVE.slice(0, 2).map(s => ({ type: "song", ai: s.ai, audio: s.mix, vocals: s.vocals, title: s.title,
    sn: s.score_none, tn: s.thr_none, sa: s.score_aug, ta: s.thr_aug }));
  const clips = [dry[0], songs[0], dry[1], songs[1]].filter(Boolean);
  const votes = clips.map(() => null);
  let checked = false;
  const name = ai => ai ? "AI" : "Human";

  box.innerHTML = `
    <h2>Can you tell?</h2>
    <p>${songs.length
      ? "Four voices: two are studio vocals without music, two are songs with accompaniment."
      : "Two studio vocals without music (the songs with accompaniment are only played in the live demo, for copyright reasons)."}
      For each one, decide whether the singer is a real person or AI, then check your answers and see what our detector says.</p>
    <div class="g-grid" id="g-grid"></div>
    <div class="g-actions"><button class="g-check" id="g-check" disabled>Check answers</button>
      <button class="g-reset" id="g-reset">Start over</button></div>
    <div id="g-score"></div>`;

  const grid = document.getElementById("g-grid"), check = document.getElementById("g-check");

  function render() {
    grid.innerHTML = clips.map((c, k) => {
      const v = votes[k], right = v !== null && v === c.ai;
      let ans = "";
      if (checked) {
        const dc = c.sn > c.tn, da = c.sa > c.ta;
        ans = `<div class="g-ans">
          <div class="g-truth ${right ? "ok" : "bad"}">It's ${c.ai ? "AI" : "a real singer"}</div>
          <div class="g-muted">${c.type === "song" ? c.title : "Studio recording of the voice only, not edited"}</div>
          ${c.type === "song" ? `<div class="g-muted" style="margin:6px 0">What the detector hears (vocals separated with Demucs):
            <audio controls preload="none" src="${c.vocals}"></audio></div>` : ""}
          <div style="margin-top:6px">Detector trained on clean audio: <b class="${dc === c.ai ? "ok" : "bad"}">${name(dc)}</b> (score ${c.sn.toFixed(2)})<br>
          Detector trained with edits: <b class="${da === c.ai ? "ok" : "bad"}">${name(da)}</b> (score ${c.sa.toFixed(2)})</div></div>`;
      }
      return `<div class="g-clip ${checked ? (right ? "ok" : "bad") : ""}">
        <div class="g-head"><span class="g-num">Voice ${k + 1}</span><span class="g-kind">${c.type === "song" ? "with music" : "voice only"}</span></div>
        <audio controls preload="auto" src="${c.audio}"></audio>
        <div class="g-pick">
          <button data-k="${k}" data-ai="0" class="${v === false ? "on" : ""}" ${checked ? "disabled" : ""}>Human</button>
          <button data-k="${k}" data-ai="1" class="${v === true ? "on" : ""}" ${checked ? "disabled" : ""}>AI</button>
        </div>${ans}</div>`;
    }).join("");
    grid.querySelectorAll(".g-pick button").forEach(b => b.onclick = () => { votes[+b.dataset.k] = b.dataset.ai === "1"; render(); });
    grid.querySelectorAll("audio").forEach(a => a.addEventListener("play", () =>
      document.querySelectorAll("audio").forEach(o => { if (o !== a) o.pause(); })));
    check.disabled = checked || votes.some(v => v === null) || !clips.length;

    const sc = document.getElementById("g-score");
    if (!checked) { sc.innerHTML = ""; return; }
    const n = clips.length, ok = f => clips.filter(f).length;
    sc.innerHTML = `<div class="table-wrap"><table class="g-score">
      <thead><tr><th>You</th><th>Detector, trained on clean audio</th><th>Detector, trained with edits</th></tr></thead>
      <tbody><tr><td>${ok((c, k) => votes[k] === c.ai)}/${n}</td><td>${ok(c => (c.sn > c.tn) === c.ai)}/${n}</td>
      <td>${ok(c => (c.sa > c.ta) === c.ai)}/${n}</td></tr></tbody></table></div>
      ${songs.length ? `<p class="note">Songs with music are separated with Demucs before detection. Separation is itself a processing
      step, and our results show the detectors react to processing traces. These are single examples, not an evaluation.</p>` : ""}`;
  }
  check.onclick = () => { checked = true; render(); };
  document.getElementById("g-reset").onclick = () => { votes.fill(null); checked = false; render(); };
  render();
});
