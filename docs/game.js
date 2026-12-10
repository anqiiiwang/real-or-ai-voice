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
    #game .g-truth.idk::after { content: "  🤷 you weren't sure"; color: #555; font-size: 15px; }
    #game .g-pick-idk { justify-content: center; margin-top: 8px; }
    #game .g-pick-idk button.g-idk { flex: 0 1 50%; border: 2px dashed #888; color: #444; font-weight: 400; }
    #game .g-pick-idk button.g-idk.on { background: #555; border-style: solid; color: #fff; }
    #game .g-muted { color: #555; } #game b.ok { color: #1f7a3a; } #game b.bad { color: #b3261e; }
    #game .g-actions { text-align: center; margin: 22px 0 6px; }
    #game .g-check { font: inherit; font-size: 21px; padding: 9px 38px; border: 0; border-radius: 10px; background: #1a4fa0; color: #fff; cursor: pointer; }
    #game .g-check:disabled { opacity: .35; cursor: default; }
    #game .g-reset { font: inherit; font-size: 16px; background: none; border: 0; color: #1a4fa0; text-decoration: underline; cursor: pointer; margin-left: 12px; }
    #game .g-score td { font-size: 26px; font-weight: 700; text-align: center; } #game .g-score th { text-align: center; }
    #game .g-verdict { font-size: 22px; font-weight: 700; text-align: center; margin: 4px 0 18px; line-height: 1.4; }
    #game { background: #f6f7fa; border: 1px solid #d9d9d9; border-radius: 16px; padding: 28px 34px 30px; margin-top: 22px; }
    #game .g-title { text-align: center; font-size: 40px; margin: 0 0 12px; }
    #game .g-intro { font-size: 20px; text-align: center; max-width: 720px; margin: 0 auto 10px; }
    #game .g-small { font-size: 16px; color: #555; }
    #game .g-one { max-width: 720px; margin: 18px auto 0; background: #fff; padding: 22px 26px; }
    #game .g-num { font-size: 26px; } #game .g-kind { font-size: 17px; }
    #game audio { height: 44px; }
    #game .g-pick button { font-size: 24px; padding: 12px 0; }
    #game .g-ans { font-size: 18px; } #game .g-truth { font-size: 24px; }`;
  document.head.appendChild(css);

  const D = window.DEMO, LIVE = window.LIVE || [];
  const dry = [];
  if (D && D.clips) [["ai", "Original"], ["real", "Original"]].forEach(([kind, label]) => {
    const c = D.clips.find(c => c.kind === kind), r = c && c.rows.find(r => r.label === label);
    if (r) dry.push({ type: "dry", ai: kind === "ai", audio: r.file, sn: r.score_none, tn: D.thr_none, sa: r.score_aug, ta: D.thr_aug });
  });
  // your own clips (score_song.py): songs with music first, then voice-only clips (--dry)
  const mine = LIVE.map(s => ({ type: s.dry ? "mydry" : "song", ai: s.ai, audio: s.mix, vocals: s.vocals, title: s.title,
    sn: s.score_none, tn: s.thr_none, sa: s.score_aug, ta: s.thr_aug }));
  const songs = mine.filter(c => c.type === "song").slice(0, 2);
  const myDry = mine.filter(c => c.type === "mydry").slice(0, 2);
  // voice-only slots: your own a cappella clips first, then fill up to 2 with dataset clips
  // (preferring the opposite label, so there is one real and one AI voice when possible)
  const dryUsed = myDry.slice();
  dry.slice().sort((x, y) => (myDry.some(m => m.ai === x.ai) ? 1 : 0) - (myDry.some(m => m.ai === y.ai) ? 1 : 0))
     .forEach(d => { if (dryUsed.length < 2) dryUsed.push(d); });
  const clips = [songs[0], songs[1], dryUsed[0], dryUsed[1]].filter(Boolean);
  const votes = clips.map(() => null);
  let checked = false;
  const name = ai => ai ? "AI" : "Human";

  let i = 0;                         // current clip; clips.length = final score
  box.innerHTML = `
    <h2 class="g-title">Can you tell? A listening game</h2>
    <p class="g-intro">Think you can tell a real singer from an AI? Here are ${["", "one", "two", "three", "four"][clips.length]}
      short clips of Mandarin singing: some are real people, some are AI covers. Trust your ears, pick <b>Human</b> or <b>AI</b>,
      and we'll reveal the answer, along with what our AI detector guessed. Let's see who wins: you or the AI detector!</p>
    <p class="g-intro g-small">${songs.length ? "Two clips come with music, two are voice only." :
      "Two voice-only clips (the songs with music are only played in the live demo)."}</p>
    <div id="g-stage"></div>`;
  const stage = document.getElementById("g-stage");

  function render() {
    document.querySelectorAll("#game audio").forEach(a => a.pause());
    if (!clips.length) { stage.innerHTML = "<p class='note'>No clips yet.</p>"; return; }
    if (i >= clips.length) return final();
    const c = clips[i], v = votes[i], done = v !== null, idk = v === "idk", right = done && v === c.ai;
    let ans = "";
    if (done) {
      const dc = c.sn > c.tn, da = c.sa > c.ta;
      ans = `<div class="g-ans">
        <div class="g-truth ${idk ? "idk" : right ? "ok" : "bad"}">It's ${c.ai ? "AI" : "a real singer"}</div>
        <div class="g-muted">${c.type === "dry" ? "Studio recording of the voice only, not edited" : c.title}</div>
        ${c.type === "song" ? `<div class="g-muted" style="margin:6px 0">What the detector hears (vocals separated with Demucs):
          <audio controls preload="none" src="${c.vocals}"></audio></div>` : ""}
        <div style="margin-top:6px">Detector trained on clean audio: <b class="${dc === c.ai ? "ok" : "bad"}">${name(dc)}</b> (score ${c.sn.toFixed(2)})<br>
        Detector trained with edits: <b class="${da === c.ai ? "ok" : "bad"}">${name(da)}</b> (score ${c.sa.toFixed(2)})</div>
        ${idk ? `<div class="g-muted" style="margin-top:6px">You weren't sure, and that's fair. The detector never says "I don't know": it always picks a side, even when it's wrong.</div>` : ""}</div>`;
    }
    stage.innerHTML = `
      <div class="g-clip g-one ${done && !idk ? (right ? "ok" : "bad") : ""}">
        <div class="g-head"><span class="g-num">Voice ${i + 1} of ${clips.length}</span>
          <span class="g-kind">${c.type === "song" ? "with music" : "voice only"}</span></div>
        <audio controls preload="auto" src="${c.audio}"></audio>
        <div class="g-pick">
          <button data-ai="0" class="${v === false ? "on" : ""}" ${done ? "disabled" : ""}>Human</button>
          <button data-ai="1" class="${v === true ? "on" : ""}" ${done ? "disabled" : ""}>AI</button>
        </div>
        <div class="g-pick g-pick-idk">
          <button data-ai="idk" class="g-idk ${idk ? "on" : ""}" ${done ? "disabled" : ""}>No idea 🤷</button>
        </div>${ans}</div>
      <div class="g-actions">${done
        ? `<button class="g-check" id="g-next">${i === clips.length - 1 ? "See score" : "Next →"}</button>` : ""}</div>`;
    stage.querySelectorAll(".g-pick button").forEach(b => b.onclick = () => { votes[i] = b.dataset.ai === "idk" ? "idk" : b.dataset.ai === "1"; render(); });
    const nx = document.getElementById("g-next");
    if (nx) nx.onclick = () => { i++; render(); };
  }

  function final() {
    const n = clips.length, ok = f => clips.filter(f).length;
    const you = ok((c, k) => votes[k] === c.ai), frac = n ? you / n : 0;
    const lines = frac === 1 ? [
        "Perfect score! 🏆 You beat the machine. Humanity is safe… for now.",
        "All correct! 🏆 Maybe we should hire you instead of training a detector."]
      : frac >= 0.75 ? [
        "Not bad at all! 💪 Humanity lives to fight another day.",
        "Pretty sharp ears! 💪 The AI singers are getting a little nervous."]
      : frac > 0 ? [
        "Humanity is losing this one. 😵‍💫 A few more years like this and we won't stand a chance.",
        "The AI singers are winning. 🤖 Time to practise your \"I welcome our new robot overlords\" speech.",
        "Your ears have been officially fooled. 🫠 Don't worry, so has everyone else."]
      : [
        "Zero. 🫠 Humanity, it was nice knowing you.",
        "Not a single one. 🤖 The machines thank you for your cooperation."];
    const verdict = lines[Math.floor(Math.random() * lines.length)];
    stage.innerHTML = `<div class="g-verdict">${verdict}</div><div class="table-wrap"><table class="g-score">
      <thead><tr><th>You</th><th>Detector, trained on clean audio</th><th>Detector, trained with edits</th></tr></thead>
      <tbody><tr><td>${you}/${n}${votes.filter(v => v === "idk").length
        ? `<div style="font-size:15px;font-weight:400;color:#555">${votes.filter(v => v === "idk").length} × not sure</div>` : ""}</td><td>${ok(c => (c.sn > c.tn) === c.ai)}/${n}</td>
      <td>${ok(c => (c.sa > c.ta) === c.ai)}/${n}</td></tr></tbody></table></div>
      ${songs.length ? `<p class="note">Songs with music are separated with Demucs before detection. Separation is itself a processing
      step, and our results show the detectors react to processing traces. These are single examples, not an evaluation.</p>` : ""}
      <div class="g-actions"><button class="g-reset" id="g-reset">Play again</button></div>`;
    document.getElementById("g-reset").onclick = () => { votes.fill(null); i = 0; render(); };
  }
  render();
});
