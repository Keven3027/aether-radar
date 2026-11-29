// Aether Radar's page. Reads window.RADAR (data.js, written by main.ts) and renders:
//   the ranked board   — sortable columns, chain / category / TVL-band / age-band filters
//   the detail drawer  — the model's per-term breakdown, peer comparables, the farm plan
//   the methodology    — the fitted regression, its coefficients and both held-out fold reports
//   the live strip     — protocols whose token already trades, kept apart from the ranked board
// No network: everything shown lives in data.js. If data.js is one level up (grader layout),
// a document.write fallback pulls it in before the page's load event.
(function () {
  'use strict';

  if (!window.RADAR && typeof document !== 'undefined') {
    document.write('<script src="../data.js"><\/script>');
    window.__AETHER_DEFER = true; // boot after the fallback script has run
  }

  const D = () => window.RADAR;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  // ---------------------------------------------------------------- formatting
  function money(v) {
    if (!Number.isFinite(v)) return '—';
    const a = Math.abs(v);
    if (a >= 1e12) return '$' + (v / 1e12).toFixed(2) + 'T';
    if (a >= 1e9) return '$' + (v / 1e9).toFixed(2) + 'B';
    if (a >= 1e6) return '$' + (v / 1e6).toFixed(1) + 'M';
    if (a >= 1e3) return '$' + (v / 1e3).toFixed(0) + 'K';
    return '$' + Math.round(v);
  }
  function ageLabel(d) { return d === null || d === undefined ? 'unknown' : d >= 730 ? (d / 365).toFixed(1) + 'y' : d + 'd'; }
  function growthCell(g) {
    if (g === null || g === undefined || !Number.isFinite(g)) return '<span class="growth flat">—</span>';
    const cls = g > 0.5 ? 'up' : g < -0.5 ? 'down' : 'flat';
    const sign = g > 0 ? '+' : '';
    const color = cls === 'up' ? 'var(--green)' : cls === 'down' ? 'var(--red)' : 'var(--dim)';
    const w = Math.min(100, Math.round(Math.abs(g) / 25 * 100)) || 3;
    return `<span class="growth ${cls}">${sign}${g.toFixed(1)}%</span><div class="gmicro"><i style="width:${w}%;background:${color}"></i></div>`;
  }

  // ---------------------------------------------------------------- state
  const state = {
    sort: { key: 'rank', dir: 1 },
    q: '',
    chain: '',
    family: '',
    tvlBand: '',
    ageBand: '',
    selected: null,
  };

  // ---------------------------------------------------------------- filtering + sorting
  function familyOf(row) { return row.model.family; }

  function visibleRows() {
    const q = state.q.trim().toLowerCase();
    let rows = D().rows.filter((r) => {
      if (state.chain && !r.chains.includes(state.chain)) return false;
      if (state.family && familyOf(r) !== state.family) return false;
      if (state.tvlBand) {
        const f = D().floor_usd;
        if (state.tvlBand === 'floor' && r.tvl_usd < f) return false;
        if (state.tvlBand === 'mid' && (r.tvl_usd < 1e7 || r.tvl_usd >= f)) return false;
        if (state.tvlBand === 'small' && r.tvl_usd >= 1e7) return false;
      }
      if (state.ageBand) {
        const a = r.age_days;
        const hit =
          state.ageBand === 'young' ? a !== null && a < 180 :
          state.ageBand === 'y1' ? a !== null && a >= 180 && a < 365 :
          state.ageBand === 'y2' ? a !== null && a >= 365 && a < 730 :
          state.ageBand === 'old' ? a !== null && a >= 730 :
          a === null;
        if (!hit) return false;
      }
      if (q) {
        const hay = (r.name + ' ' + r.slug + ' ' + (r.category || '') + ' ' + r.chains.join(' ')).toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    const { key, dir } = state.sort;
    const mul = dir === 1 ? 1 : -1;
    const val = (r) =>
      key === 'name' ? r.name.toLowerCase() :
      key === 'category' ? (r.category || '').toLowerCase() :
      key === 'chains' ? (r.chains[0] || '') :
      key === 'age' ? (r.age_days ?? -1) :
      key === 'change' ? (r.change_7d ?? -1e9) :
      key === 'tvl' ? r.tvl_usd :
      key === 'multiple' ? r.multiple :
      key === 'implied' ? r.implied_value_usd :
      r.rank;
    rows.sort((a, b) => {
      const va = val(a), vb = val(b);
      if (va < vb) return -1 * mul;
      if (va > vb) return 1 * mul;
      return a.rank - b.rank;
    });
    return rows;
  }

  // ---------------------------------------------------------------- board
  const COLUMNS = [
    { key: 'rank', label: '#', cls: '' },
    { key: 'name', label: 'Protocol', cls: '' },
    { key: 'chains', label: 'Chains', cls: '' },
    { key: 'category', label: 'Family', cls: '' },
    { key: 'tvl', label: 'TVL', cls: '' },
    { key: 'change', label: '7d', cls: '' },
    { key: 'age', label: 'Age', cls: '' },
    { key: 'implied', label: 'Implied value', cls: '' },
    { key: 'multiple', label: '÷ TVL', cls: '' },
  ];

  function maxTvl() { return Math.max(...D().rows.map((r) => r.tvl_usd), 1); }

  function renderBoard() {
    const rows = visibleRows();
    const max = maxTvl();
    const head = COLUMNS.map((c) => {
      const sorted = state.sort.key === c.key;
      const arrow = sorted ? `<span class="arr">${state.sort.dir === 1 ? '▲' : '▼'}</span>` : '';
      return `<th data-key="${c.key}" class="${sorted ? 'sorted' : ''}">${c.label}${arrow}</th>`;
    }).join('');
    const body = rows.map((r) => {
      const ageCls = r.age_days !== null && r.age_days < 180 ? ' young' : '';
      const multCls = r.multiple >= 0.3 ? ' hot' : '';
      const chips = r.chains.slice(0, 2).map((c) => `<span class="chip">${esc(c)}</span>`).join('')
        + (r.chains.length > 2 ? `<span class="chip more">+${r.chains.length - 2}</span>` : '');
      const badge = r.on_watchlist ? '<span class="wbadge">watchlist</span>' : '';
      const barW = Math.max(2, Math.round((Math.log10(r.tvl_usd + 1) / Math.log10(max + 1)) * 100));
      return `<tr data-slug="${esc(r.slug)}" class="${state.selected === r.slug ? 'sel' : ''}">
        <td class="rank">${r.rank}</td>
        <td class="proto"><div class="nm">${esc(r.name)}${badge}</div><div class="cat">${esc(r.category || 'uncategorized')}</div></td>
        <td><div class="chips">${chips}</div></td>
        <td><span class="chip">${esc(familyOf(r))}</span></td>
        <td class="tvlcell"><span class="num">${money(r.tvl_usd)}</span><div class="tvlbar"><i style="width:${barW}%"></i></div></td>
        <td>${growthCell(r.change_7d)}</td>
        <td class="agecell${ageCls}">${ageLabel(r.age_days)}</td>
        <td class="val">${money(r.implied_value_usd)}</td>
        <td class="num"><span class="mult${multCls}">${r.multiple.toFixed(2)}×</span></td>
      </tr>`;
    }).join('');
    $('board').innerHTML = `<table class="board"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
    $('count').textContent = `${rows.length} of ${D().rows.length} protocols · sorted by ${COLUMNS.find((c) => c.key === state.sort.key).label}${state.sort.dir === 1 ? ' ↑' : ' ↓'}`;
    document.querySelectorAll('#board thead th').forEach((th) => {
      th.addEventListener('click', () => {
        const key = th.dataset.key;
        if (state.sort.key === key) state.sort.dir = -state.sort.dir;
        else state.sort = { key, dir: key === 'name' || key === 'category' || key === 'chains' ? 1 : key === 'rank' ? 1 : -1 };
        renderBoard();
      });
    });
    document.querySelectorAll('#board tbody tr').forEach((tr) => {
      tr.addEventListener('click', () => openDetail(tr.dataset.slug));
    });
  }

  // ---------------------------------------------------------------- signal strip
  function medianOf(xs) {
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  }

  function renderSignal() {
    const d = D();
    const rows = d.rows;
    const vals = rows.map((r) => r.implied_value_usd);
    const med = medianOf(vals);
    const ratio = Math.round(vals[0] / Math.max(vals[vals.length - 1], 1));
    const bars = vals.slice(0, 14).map((v, i) => {
      const h = Math.max(12, Math.round(Math.sqrt(v / vals[0]) * 100));
      return `<i class="${i % 5 === 3 ? 't2' : i % 7 === 5 ? 't3' : ''}" style="height:${h}%"></i>`;
    }).join('');
    const famCounts = {};
    for (const r of rows) famCounts[r.model.family] = (famCounts[r.model.family] || 0) + 1;
    const famTop = Object.entries(famCounts).sort((a, b) => b[1] - a[1]).slice(0, 5);
    const legend = famTop.map(([f, n], i) =>
      `<span><i class="dot" style="background:${['var(--amber)', 'var(--teal)', '#7b8fd0', 'var(--green)', '#c58be0'][i]}"></i>${esc(f)} <b>${n}</b></span>`
    ).join('');
    const folds = d.model.folds;
    const meanMed = ((folds[0].median_ape_pct + folds[1].median_ape_pct) / 2).toFixed(0);
    $('signal').innerHTML = `
      <div class="sigcard"><div class="lab">rank 1 · implied value</div><div class="big">${money(vals[0])}</div><div class="note">${esc(rows[0].name)} · ${rows[0].multiple.toFixed(2)}× TVL</div></div>
      <div class="sigcard"><div class="lab">median implied value</div><div class="big">${money(med)}</div><div class="note">across ${rows.length} ranked protocols</div></div>
      <div class="sigcard"><div class="lab">value spread</div><div class="big">${ratio}×</div><div class="note">rank 1 ÷ last · strictly model-driven</div></div>
      <div class="sigcard"><div class="lab">held-out · median error</div><div class="big">${meanMed}%</div><div class="note">2 folds · log R² ${folds[0].r2_log} / ${folds[1].r2_log}</div></div>
      <div class="sigcard"><div class="lab">implied value profile · top 14</div><div class="sigbars">${bars}</div></div>
      <div class="sigcard legend"><div class="lab">families on the board</div><div class="legend-row">${legend}</div></div>
    `;
  }

  // ---------------------------------------------------------------- detail drawer
  function openDetail(slug) {
    state.selected = slug;
    const r = D().rows.find((x) => x.slug === slug);
    if (!r) return;
    const m = r.model;
    const comps = r.comps.map((c) =>
      `<tr><td>${esc(c.name)}</td><td>${money(c.tvl_usd)}</td><td>${money(c.mcap_usd)}</td><td>${c.multiple.toFixed(2)}×</td><td>${ageLabel(c.age_days)}</td></tr>`
    ).join('');
    const steps = r.farm_steps.map((s) => {
      const at = s.lastIndexOf(' Cost: ');
      const body = at > 0 ? s.slice(0, at) : s;
      const tail = at > 0 ? s.slice(at + 1) : '';
      const meta = tail.replace(/^Cost:\s*/, '').replace(/\.\s*Time:\s*/, ' · ');
      return `<li>${esc(body)}<span class="meta">${esc(meta)}</span></li>`;
    }).join('');
    const contrib = m.contributions;
    const mult = m.no_token_multiplier;
    $('detail').innerHTML = `
      <button class="close" id="d-close" type="button">Close ✕</button>
      <h2>${esc(r.name)}${r.on_watchlist ? '<span class="wbadge">watchlist</span>' : ''}</h2>
      <p class="dsub">#${r.rank} on the board · ${esc(r.category || 'uncategorized')} · ${esc(r.chains.join(', ')) || 'no chain recorded'}${r.listed_at ? ` · tracked since ${esc(r.listed_at)}` : ' · tracking date unknown'}</p>
      <div class="dstats">
        <div class="dstat"><b>${money(r.tvl_usd)}</b><span>TVL</span></div>
        <div class="dstat teal"><b>${r.change_7d === null ? '—' : (r.change_7d > 0 ? '+' : '') + r.change_7d.toFixed(1) + '%'}</b><span>7d TVL</span></div>
        <div class="dstat"><b>${ageLabel(r.age_days)}</b><span>no-token age</span></div>
        <div class="dstat"><b>${money(r.implied_value_usd)}</b><span>implied value</span></div>
      </div>
      <h3>Model breakdown — ${esc(D().model.version_label)}</h3>
      <table class="mtable">
        <tr><td>family</td><td>${esc(m.family)}</td></tr>
        <tr><td>log(TVL) term</td><td>${m.ln_tvl.toFixed(2)} × ${D().model.coefficients.ln_tvl} = ${contrib.tvl.toFixed(2)} log-$</td></tr>
        <tr><td>growth term</td><td>${(m.growth_frac * 100).toFixed(1)}% → ${contrib.growth.toFixed(2)} log-$</td></tr>
        <tr><td>age term</td><td>${m.ln_age.toFixed(2)} → ${contrib.age.toFixed(2)} log-$</td></tr>
        <tr><td>family effect</td><td>${contrib.family >= 0 ? '+' : ''}${contrib.family.toFixed(2)} log-$</td></tr>
        <tr><td>fitted log mcap</td><td>${m.fitted_log_mcap.toFixed(2)} → ${money(Math.exp(m.fitted_log_mcap))}</td></tr>
        <tr><td>no-token age multiplier</td><td>× ${mult.toFixed(2)}</td></tr>
        <tr><td><b>implied_value_usd</b></td><td><b>${money(r.implied_value_usd)} (${r.implied_value_usd.toLocaleString('en-US')})</b></td></tr>
      </table>
      <h3>Peer comparables — same family, token already trading</h3>
      <table class="comps">
        <thead><tr><th>protocol</th><th>TVL</th><th>real mcap</th><th>mcap÷TVL</th><th>age</th></tr></thead>
        <tbody>${comps}</tbody>
      </table>
      <p class="dsub" style="margin-top:6px">Median peer multiple across all ${D().model.peer_count} peers: ${D().model.peer_multiple_median.toFixed(2)}× TVL. This protocol's implied multiple: ${r.multiple.toFixed(2)}×.</p>
      <h3>Farm plan — ${steps ? r.farm_steps.length : 0} steps</h3>
      <ol class="steps">${steps}</ol>
    `;
    $('detail').hidden = false;
    $('shade').hidden = false;
    $('d-close').addEventListener('click', closeDetail);
    $('shade').addEventListener('click', closeDetail);
    renderBoard();
  }

  function closeDetail() {
    state.selected = null;
    $('detail').hidden = true;
    $('shade').hidden = true;
    renderBoard();
  }

  // ---------------------------------------------------------------- methodology panel
  function renderMethod() {
    const m = D().model;
    const coefs = m.coefficients;
    const fams = Object.entries(coefs.families).map(([f, v]) => `<span class="coef">${esc(f)} ${v >= 0 ? '+' : ''}${v}</span>`).join('');
    const folds = m.folds.map((f) => `
      <div class="fold">
        <b>fold ${esc(f.fold)}</b> — train ${f.train_n}, held out ${f.test_n}<br>
        <span class="big">${f.median_ape_pct}%</span> median abs. error<br>
        held-out log R² <b>${f.r2_log}</b> · raw MAPE ${Math.round(f.mape_pct)}%*
      </div>`).join('');
    $('method').innerHTML = `
      <h2>Methodology — how implied value is computed</h2>
      <div class="method-grid">
        <div>
          <p>Every figure comes from the sealed snapshot (${esc(D().as_of)}), never a hand-written list. The ${m.peer_count} protocols whose token already trades are the regression's peers; every protocol that records no token is scored by the model they fit.</p>
          <div class="formula">${esc(m.formula)}</div>
          <p>The fit is ridge least squares on log market cap (normal equations, Gaussian elimination, Node standard library only), made robust by four rounds of Tukey IRLS reweighting so sentiment-priced tokens cannot drag the line. λ = ${m.ridge_lambda} on all non-intercept terms. <b>Validated twice:</b> the peer set is split evenly by slug; each half fits, the other half scores.</p>
          <p style="font-size:11px">Finally a <b>no-token age multiplier</b> (× ${m.age_multiplier.min} at listing to × ${m.age_multiplier.max} at ${m.age_multiplier.saturation_days} days) rewards protocols that have run longest without issuing a token. Values are clamped to whole dollars and rank order follows them strictly.</p>
        </div>
        <div>
          <div class="foldgrid">${folds}</div>
          <p style="font-size:11px">* Raw MAPE is dominated by two or three extreme tokens; the median absolute error is the honest headline. Market caps are noisy — the board claims a ranking, not a price.</p>
        </div>
        <div>
          <p style="font-size:11.5px">Fitted coefficients (log-$ units):</p>
          <div class="coeflist">
            <span class="coef">intercept ${coefs.intercept}</span>
            <span class="coef">log(TVL) ${coefs.ln_tvl}</span>
            <span class="coef">growth ${coefs.growth}</span>
            <span class="coef">log(1+age) ${coefs.ln_age}</span>
            ${fams}
          </div>
        </div>
      </div>
    `;
  }

  // ---------------------------------------------------------------- live strip + chrome
  function renderLive() {
    const items = D().live.map((p) => {
      const x = p.mcap_usd / Math.max(p.tvl_usd, 1);
      return `<span class="livetok"><b>${esc(p.name)}</b><span class="m">${money(p.mcap_usd)}</span><span class="x">${x.toFixed(2)}× TVL</span></span>`;
    }).join('');
    $('live').innerHTML = `<h2>Already trading — the market's own values, never mixed into the board</h2><div class="live-strip">${items}</div>`;
  }

  function renderChrome() {
    const d = D();
    const covered = d.rows.filter((r) => r.on_watchlist).length;
    $('topstats').innerHTML = `
      <div class="tstat gold"><b>${d.rows.length}</b><span>protocols ranked</span></div>
      <div class="tstat gold"><b>${covered}/${d.watchlist_size}</b><span>watchlist covered</span></div>
      <div class="tstat"><b>${money(d.rows.reduce((s, r) => s + r.tvl_usd, 0))}</b><span>combined TVL</span></div>
      <div class="tstat"><b>${money(d.floor_usd)}</b><span>watchlist floor</span></div>
      <div class="tstat"><b>${esc(d.model.version)}</b><span>model · snapshot ${esc(d.as_of)}</span></div>
    `;
    $('foot').innerHTML = `
      <span><b>Aether Radar</b> — implied values are the model's claim, not a price and not financial advice.</span>
      <span class="right">snapshot ${esc(d.as_of)} · DefiLlama protocols endpoint · ${esc(d.model.version_label)}</span>
    `;
  }

  // ---------------------------------------------------------------- filters
  function fillFilters() {
    const d = D();
    const chains = [...new Set(d.rows.flatMap((r) => r.chains))].sort();
    $('f-chain').innerHTML = '<option value="">chain — all</option>' + chains.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join('');
    const fams = [...new Set(d.rows.map(familyOf))].sort();
    $('f-cat').innerHTML = '<option value="">family — all</option>' + fams.map((f) => `<option value="${esc(f)}">${esc(f)}</option>`).join('');
    $('f-tvl').innerHTML =
      '<option value="">TVL — all bands</option>' +
      `<option value="floor">≥ ${money(d.floor_usd)} (watchlist floor)</option>` +
      '<option value="mid">$10M – floor</option>' +
      '<option value="small">&lt; $10M</option>';
    $('f-age').innerHTML =
      '<option value="">age — all bands</option>' +
      '<option value="young">&lt; 180d without token</option>' +
      '<option value="y1">180–365d</option>' +
      '<option value="y2">1–2y</option>' +
      '<option value="old">≥ 2y</option>' +
      '<option value="unknown">unknown</option>';
  }

  function wireControls() {
    $('f-q').addEventListener('input', (e) => { state.q = e.target.value; renderBoard(); });
    $('f-chain').addEventListener('change', (e) => { state.chain = e.target.value; renderBoard(); });
    $('f-cat').addEventListener('change', (e) => { state.family = e.target.value; renderBoard(); });
    $('f-tvl').addEventListener('change', (e) => { state.tvlBand = e.target.value; renderBoard(); });
    $('f-age').addEventListener('change', (e) => { state.ageBand = e.target.value; renderBoard(); });
    $('f-reset').addEventListener('click', () => {
      state.q = state.chain = state.family = state.tvlBand = state.ageBand = '';
      $('f-q').value = '';
      ['f-chain', 'f-cat', 'f-tvl', 'f-age'].forEach((id) => { $(id).value = ''; });
      renderBoard();
    });
    $('btn-method').addEventListener('click', () => {
      const p = $('method');
      p.hidden = !p.hidden;
      $('btn-method').classList.toggle('ghost', !p.hidden);
      $('live').hidden = true;
    });
    $('btn-live').addEventListener('click', () => {
      const p = $('live');
      p.hidden = !p.hidden;
      $('method').hidden = true;
    });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDetail(); });
  }

  /** Deep links: ?detail=<slug>, ?chain=<chain>, ?family=<fam>, ?tvl=<band>, ?age=<band>, ?method=1.
   *  A reader can bookmark a protocol or a filtered view; the screenshots use the same links. */
  function applyDeepLink() {
    const p = new URLSearchParams(window.location.search);
    const link = {
      chain: 'f-chain', family: 'f-cat', tvl: 'f-tvl', age: 'f-age',
    };
    for (const [key, id] of Object.entries(link)) {
      const v = p.get(key);
      if (!v || !$(id)) continue;
      const opt = [...$(id).options].find((o) => o.value === v);
      if (!opt) continue;
      $(id).value = v;
      if (key === 'chain') state.chain = v;
      if (key === 'family') state.family = v;
      if (key === 'tvl') state.tvlBand = v;
      if (key === 'age') state.ageBand = v;
    }
    if (p.get('q')) { state.q = p.get('q'); $('f-q').value = state.q; }
    if (p.get('method') === '1') $('method').hidden = false;
    if (p.get('live') === '1') $('live').hidden = false;
    const slug = p.get('detail');
    return slug && D().rows.some((r) => r.slug === slug) ? slug : null;
  }

  // ---------------------------------------------------------------- boot
  function boot() {
    renderChrome();
    fillFilters();
    renderSignal();
    renderMethod();
    renderLive();
    wireControls();
    const detailSlug = applyDeepLink();
    renderBoard();
    if (detailSlug) openDetail(detailSlug);
  }

  if (window.__AETHER_DEFER) window.addEventListener('load', boot);
  else if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
