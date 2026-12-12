// Turath AI "Try it and learn": everything here comes from the study's saved test predictions
// (results/final/colab_step26/P3R_test_predictions_v2.csv, 481 crops, DL-1 frozen MobileNetV2 and RBF-SVM).
(function () {
  const $ = id => document.getElementById(id);
  const pct = x => (100 * x).toFixed(0) + '%';
  Promise.all([fetch('assets/learn/test_predictions.json').then(r => r.json()),
               fetch('assets/learn/error_tiles.json').then(r => r.json())]).then(([P, tiles]) => {
    const rows = P.rows.map(r => ({ t: r[0], d: r[1], c: r[2], s: r[3], ph: r[4] }));
    const classes = [...new Set(rows.map(r => r.t))].sort();
    const pairCount = (t, p) => rows.filter(r => r.t === t && r.d === p).length;

    // tabs
    document.querySelectorAll('.learn-tabs button').forEach(b => b.onclick = () => {
      document.querySelectorAll('.learn-tabs button').forEach(x => x.setAttribute('aria-selected', x === b));
      document.querySelectorAll('.learn-pane').forEach(p => p.hidden = p.id !== b.dataset.pane);
    });

    // 1. quiz
    let qi = 0, score = 0, answered = 0, locked = false;
    function showQ() {
      const q = tiles[qi]; locked = false;
      $('q-img').src = q.img; $('q-num').textContent = `Crop ${qi + 1} of ${tiles.length}`;
      $('q-said').textContent = q.pred;
      let dis = classes[(qi * 7 + 3) % classes.length];
      for (let k = 1; dis === q.true || dis === q.pred; k++) dis = classes[(qi * 7 + 3 + k) % classes.length];
      const opts = [q.true, q.pred, dis].sort();
      $('q-opts').innerHTML = opts.map(o => `<button class="opt">${o}</button>`).join('');
      $('q-res').innerHTML = '';
      $('q-opts').querySelectorAll('button').forEach(b => b.onclick = () => {
        if (locked) return; locked = true; answered++;
        const ok = b.textContent === q.true; if (ok) score++;
        $('q-opts').querySelectorAll('button').forEach(x => {
          if (x.textContent === q.true) x.classList.add('right'); else if (x === b) x.classList.add('wrong'); });
        const n = pairCount(q.true, q.pred), nt = rows.filter(r => r.t === q.true).length;
        $('q-res').innerHTML = `<p><strong>${ok ? 'Correct.' : 'Not quite.'}</strong> The true motif is <strong>${q.true}</strong>; the model said <strong>${q.pred}</strong>.</p>
          <p>In the test set, the model labelled ${n} of the ${nt} ${q.true} crops as ${q.pred}, one of its most frequent mistakes.
          <span class="muted">Possible reasons (not tested): blur, low resolution and crops that show only part of a motif remove the small details that separate similar motifs.</span></p>`;
        $('q-score').textContent = `Your score: ${score} / ${answered}`;
      });
    }
    $('q-next').onclick = () => { qi = (qi + 1) % tiles.length; showQ(); };
    showQ();

    // 2. confidence explorer
    const bins = 10;
    function hist() {
      const R = Array(bins).fill(0), W = Array(bins).fill(0);
      rows.forEach(r => { const b = Math.min(bins - 1, Math.floor(r.c * bins)); (r.t === r.d ? R : W)[b]++; });
      const max = Math.max(...R.map((v, i) => v + W[i])), H = 160, bw = 52;
      let s = `<svg viewBox="0 0 ${bins * bw + 40} ${H + 46}" role="img" aria-label="Histogram of model confidence for right and wrong test predictions">`;
      for (let i = 0; i < bins; i++) {
        const hr = R[i] / max * H, hw = W[i] / max * H, x = 30 + i * bw;
        s += `<rect class="bar-r" x="${x}" y="${H - hr - hw + 10}" width="${bw - 8}" height="${hr}"/><rect class="bar-w" x="${x}" y="${H - hw + 10}" width="${bw - 8}" height="${hw}"/>`;
        s += `<text x="${x - 4}" y="${H + 28}" text-anchor="middle">${i * 10}</text>`;
      }
      s += `<text x="${30 + bins * bw - 4}" y="${H + 28}" text-anchor="middle">100</text><line id="thr-line" x1="0" x2="0" y1="6" y2="${H + 12}"/><text x="${bins * bw / 2 + 20}" y="${H + 44}" text-anchor="middle">top score (%)</text></svg>`;
      $('c-hist').innerHTML = s;
    }
    function conf() {
      const t = +$('c-thr').value / 100; $('c-thr-val').textContent = pct(t);
      const hi = rows.filter(r => r.c >= t), lo = rows.filter(r => r.c < t);
      const acc = a => a.length ? a.filter(r => r.t === r.d).length / a.length : NaN;
      const wrongHi = hi.filter(r => r.t !== r.d).length;
      $('c-stats').innerHTML = `<div class="stat"><b>${lo.length}</b><span>crops flagged (top score below ${pct(t)})</span></div>
        <div class="stat"><b>${isNaN(acc(lo)) ? '–' : pct(acc(lo))}</b><span>accuracy on flagged crops</span></div>
        <div class="stat"><b>${isNaN(acc(hi)) ? '–' : pct(acc(hi))}</b><span>accuracy on the other ${hi.length}</span></div>
        <div class="stat"><b>${wrongHi}</b><span>wrong answers that are <em>not</em> flagged</span></div>`;
      const l = $('thr-line'); if (l) { const x = 30 + t * bins * 52 - 4; l.setAttribute('x1', x); l.setAttribute('x2', x); }
    }
    hist(); $('c-thr').oninput = conf; conf();

    // 3. class explorer
    $('k-sel').innerHTML = classes.map(c => `<option>${c}</option>`).join('');
    function cls() {
      const c = $('k-sel').value, a = rows.filter(r => r.t === c), n = a.length;
      const dl = a.filter(r => r.d === c).length, sv = a.filter(r => r.s === c).length;
      const conf = {}; a.filter(r => r.d !== c).forEach(r => conf[r.d] = (conf[r.d] || 0) + 1);
      const top = Object.entries(conf).sort((x, y) => y[1] - x[1]).slice(0, 3);
      const into = rows.filter(r => r.d === c && r.t !== c).length;
      const photos = new Set(a.map(r => r.ph)).size;
      $('k-out').innerHTML = `<div class="stat"><b>${n}</b><span>test crops from ${photos} photo${photos > 1 ? 's' : ''}</span></div>
        <div class="stat"><b>${dl} / ${n}</b><span>right: MobileNetV2 (DL-1)</span></div>
        <div class="stat"><b>${sv} / ${n}</b><span>right: RBF-SVM</span></div>
        <div class="stat"><b>${into}</b><span>other crops wrongly called ${c}</span></div>
        <p class="wide">${top.length ? 'MobileNetV2 most often confuses it with: ' + top.map(([k, v]) => `<strong>${k}</strong> (${v})`).join(', ') + '.' : 'MobileNetV2 got every test crop of this motif right.'}
        ${n < 10 ? ' <span class="muted">Few test crops, so treat these numbers with care.</span>' : ''}</p>`;
    }
    $('k-sel').onchange = cls; cls();
  }).catch(() => { const e = $('learn-err'); if (e) e.hidden = false; });
})();
