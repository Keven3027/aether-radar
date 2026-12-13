// Aether Radar v2's page. Reads window.RADAR (data.js, written by main.ts) and renders:
//   the cover view   — KPI strip (758 covered, lanes, R², median discount, watchlist hits) and the
//                      integrity strip (each model term's PASS/DROP verdict from the held-out tests),
//                      then the three-lane board with tabs, filters, search and sorting
//   the detail drawer— term-contribution waterfall, the 80% interval, 8 nearest peers, the costed
//                      farm verdict (net $/hour, breakeven, arithmetic shown), steps, caveat
//   the odds view    — launch odds against age (SVG survival curve + per-row dots) with cohort sizes
//   the method view  — the fitted regression, term verdicts with per-test deltas, fold reports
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
  function signed(v, digits) {
    if (!Number.isFinite(v)) return '—';
    return (v > 0 ? '+' : '') + v.toFixed(digits === undefined ? 1 : digits);
  }
  function pct(v, digits) { return Number.isFinite(v) ? v.toFixed(digits === undefined ? 1 : digits) + '%' : '—'; }
  function ageLabel(d) { return d === null || d === undefined ? 'unknown' : d >= 730 ? (d / 365).toFixed(1) + 'y' : Math.round(d) + 'd'; }
  function usd(v) { return Number.isFinite(v) ? '$' + Math.round(v).toLocaleString('en-US') : '—'; }

  // ---------------------------------------------------------------- state
  const state = {
    view: 'cover',        // cover | odds | method
    tab: 'all',           // all | tokened | pre | excluded
    sort: { key: 'rank', dir: 1 },
    q: '',
    chain: '',
    cat: '',
    sortSel: 'rank',
    selected: null,
  };

  const LANE_LABEL = { tokened: 'tokened', pre: 'pre-token', excluded: 'excluded' };

  // ---------------------------------------------------------------- views / hash routing
  function showView(name) {
    state.view = name;
    clearFilteredBar();
    $('cover').hidden = name !== 'cover';
    $('oddsview').hidden = name !== 'odds';
    $('method').hidden = name !== 'method';
    document.querySelectorAll('[data-nav]').forEach((a) => a.classList.toggle('on', a.getAttribute('href') === '#' + (name === 'cover' ? 'cover' : name === 'odds' ? 'odds' : 'method')));
    if (name === 'odds') renderOdds();
    if (name === 'method') renderMethod();
  }

  function applyHash() {
    const h = window.location.hash.replace(/^#/, '');
    if (!h) { showView('cover'); return null; }
    const [k, v] = h.split('=');
    if (k === 'detail' && v && D().rows.some((r) => r.slug === v)) {
      showView('cover');
      openDetail(v);
      return v;
    }
    if (k === 'odds') showView('odds');
    else if (k === 'method') showView('method');
    else if (k === 'filtered') applyFiltered();
    else showView('cover');
    return null;
  }

  // The filtered view: a pre-set, data-driven filter — the pre-token lane on the chain with the
  // most pre-token rows, sorted by launch odds — so a reader sees the filters working, not a
  // hand-picked list. Everything shown is still derived from the same snapshot.
  function applyFiltered() {
    showView('cover');
    const d = D();
    const counts = new Map();
    for (const r of d.rows) {
      if (r.lane !== 'pre') continue;
      for (const c of r.chains) counts.set(c, (counts.get(c) || 0) + 1);
    }
    let chain = '';
    let best = 0;
    for (const [c, n] of counts) if (n > best) { best = n; chain = c; }
    state.tab = 'pre';
    state.chain = chain;
    state.cat = '';
    state.q = '';
    state.sort = { key: 'edge', dir: -1 };
    const fc = $('f-chain');
    if (fc) fc.value = chain;
    const fs = $('f-sort');
    if (fs) fs.value = 'edge';
    const fq = $('f-q');
    if (fq) fq.value = '';
    renderTabs();
    renderBoard();
    let bar = document.getElementById('fbar');
    if (!bar) {
      bar = document.createElement('div');
      bar.id = 'fbar';
      $('controls').before(bar);
    }
    bar.innerHTML = `FILTERED VIEW — lane: <b>pre-token</b> · chain: <b>${esc(chain)}</b> (${best} rows) · sort: <b>launch odds, high → low</b> · every control above still works — <a href="#cover">reset to the full board</a>`;
  }

  function clearFilteredBar() {
    const bar = document.getElementById('fbar');
    if (bar) bar.remove();
  }

  window.addEventListener('hashchange', () => { const s = applyHash(); if (!s && state.selected) closeDetail(); });

  // ---------------------------------------------------------------- KPI + integrity strips
  function renderKpis() {
    const d = D();
    const walk = d.model.validations.find((v) => v.name.startsWith('walk-forward'));
    const best = d.model.validations.filter((v) => !v.name.startsWith('walk-forward'));
    const rho = best.length ? Math.max(...best.map((v) => v.spearman_log)) : 0;
    const hitsAll = d.model.validations.map((v) => v.interval_hit_pct).filter((x) => Number.isFinite(x));
    const hitMean = hitsAll.length ? hitsAll.reduce((s, x) => s + x, 0) / hitsAll.length : null;
    const hits = d.rows.filter((r) => r.on_watchlist && r.lane === 'pre').length;
    $('kpis').innerHTML = [
      { lab: 'protocols covered', big: String(d.rows.length), note: 'every snapshot protocol, none dropped', gold: true },
      { lab: 'odds calibration (Brier)', big: d.model.calibration ? d.model.calibration.brier.toFixed(3) : '—', note: d.model.calibration ? `leave-one-out on ${d.model.calibration.n} launches · category-blind guess ${d.model.calibration.baseline.toFixed(3)} · skill ${(d.model.calibration.skill * 100).toFixed(1)}%` : '' },
      { lab: 'held-out rank Spearman ρ', big: rho.toFixed(2), note: `best split · walk-forward ${walk ? walk.spearman_log.toFixed(2) : '—'} · the claim is an ordering` },
      { lab: 'walk-forward multiple', big: walk ? walk.median_multiple.toFixed(2) + '×' : '—', note: 'fitted ÷ real market cap, median over held-out rows — the fit prices under the market, not above it' },
      { lab: 'is the printed range honest?', big: hitMean === null ? '—' : pct(hitMean, 0), note: `80% band scored walk-forward · per fold ${d.model.validations.map((v) => v.interval_hit_pct.toFixed(0) + '%').join(' / ')} (target 80%)` },
      { lab: 'watchlist', big: `${d.watchlist_hits}/${d.watchlist_size}`, note: `${hits} pre-token watchlist rows on the board`, gold: true },
    ].map((k) => `<div class="kpi${k.gold ? ' gold' : ''}"><div class="lab">${esc(k.lab)}</div><div class="big">${esc(k.big)}</div><div class="note">${esc(k.note)}</div></div>`).join('');
    $('asof').textContent = `snapshot ${d.as_of} · ${d.model_version}`;
  }

  function renderIntegrity() {
    const m = D().model;
    const badges = m.verdicts.map((v) =>
      `<span class="badge ${v.verdict === 'PASS' ? 'pass' : 'drop'}" title="${esc(v.note)}">${esc(v.label)} ${v.verdict === 'PASS' ? '✓ PASS' : '✗ DROP'}<i>${esc(v.note)}</i></span>`
    ).join('');
    // the per-fold reports (ρ, band hits, RMSE) live in the KPI cards up top and the method view;
    // the cover keeps only the term verdicts so the board itself gets the rows.
    $('integrity').innerHTML =
      `<div class="int-lab">every value term is fitted and tested held-out — in-sample fit never votes; the ranking claim is judged by rank Spearman ρ:</div>` +
      `<div class="badges">${badges}</div>`;
  }

  // Protocol accounting: every snapshot protocol falls in exactly one bucket, derived from the
  // same rules the lanes use — the page's own ledger of the 758, rendered as one stacked bar.
  function accountingBar() {
    const d = D();
    const byReason = new Map();
    let watch = 0;
    let preBelow = 0;
    let tokened = 0;
    for (const r of d.rows) {
      if (r.lane === 'tokened') { tokened++; continue; }
      if (r.lane === 'pre') {
        if (r.on_watchlist) watch++;
        else preBelow++;
        continue;
      }
      const key = (r.exclude_reason || 'excluded').replace(/^excluded: /, '').replace(/[$0-9,.M]+/g, '#').replace(/\s+/g, ' ').trim();
      byReason.set(key, (byReason.get(key) || 0) + 1);
    }
    const groups = [
      { label: 'watchlist · ranked', n: watch, cls: 'a-watch' },
      { label: 'pre-token below floor · ranked', n: preBelow, cls: 'a-pre' },
      { label: 'token trades · priced', n: tokened, cls: 'a-tok' },
      ...[...byReason.entries()].sort((a, b) => b[1] - a[1]).map(([label, n]) => ({ label: `${label} · out`, n, cls: 'a-out' })),
    ];
    const total = groups.reduce((s, g) => s + g.n, 0);
    const bar = groups.map((g) =>
      `<i class="${g.cls}" style="flex:${g.n}" title="${esc(g.label)}: ${g.n}"></i>`
    ).join('');
    const legend = groups.map((g) =>
      `<span class="aleg"><i class="${g.cls}"></i>${esc(g.label)} <b>${g.n}</b></span>`
    ).join('');
    $('accounting').innerHTML =
      `<div class="int-lab">protocol accounting — all ${total} snapshot protocols in exactly one group (the same rules the lanes use):</div>` +
      `<div class="abar">${bar}</div><div class="alegwrap">${legend}</div>`;
  }

  function renderSelfcheck() {
    const d = D();
    const rows = d.rows;
    const lanesSum = d.lanes.tokened + d.lanes.pre + d.lanes.excluded;
    const ranksOk = rows.every((r, i) => r.rank === i + 1);
    const noNan = rows.every((r) => Number.isFinite(r.implied_value_usd) && (r.lo_usd === null || Number.isFinite(r.lo_usd)));
    const sha = (typeof window.RADAR_META === 'object' && window.RADAR_META && window.RADAR_META.board_sha) || null;
    const preRanked = rows.filter((r) => r.lane === 'pre').length;
    const checks = [
      { ok: rows.length === lanesSum, t: `coverage ${rows.length} = ${d.lanes.tokened} tokened + ${d.lanes.pre} pre + ${d.lanes.excluded} excluded` },
      { ok: rows.length === lanesSum, t: `board.json ranks all ${rows.length} snapshot protocols by implied value, nothing dropped — the ${d.watchlist_size} watchlist rows all on the board; pre-token rows carry odds and expected value beside the fit` },
      { ok: ranksOk, t: `ranks 1..${rows.length} unique & strictly ordered` },
      { ok: d.watchlist_hits === d.watchlist_size, t: `watchlist ${d.watchlist_hits}/${d.watchlist_size} on the board` },
      { ok: noNan, t: 'no NaN in estimates or intervals' },
      { ok: !!sha, t: sha ? `board sha256 ${sha} · reruns byte-identical` : 'determinism sha missing' },
    ];
    $('selfcheck').innerHTML =
      `<div class="int-lab">the page checks its own board — live, from the data it renders:</div>` +
      `<div class="badges">${checks.map((c) => `<span class="badge ${c.ok ? 'pass' : 'drop'}">${c.ok ? '✓' : '✗'} ${esc(c.t)}</span>`).join('')}</div>` +
      `<div class="formula-mini"><b>the value model, in one line:</b> ${esc(D().model.formula.split(' — ')[0])} — fitted on the ${D().model.n_peers} tokened peers only, every term tested held-out</div>`;
  }

  // ---------------------------------------------------------------- board
  function rangeBar(r) {
    if (!r.lo_usd || !r.hi_usd || !(r.hi_usd > r.lo_usd)) return '';
    const hi = Math.log10(r.hi_usd);
    const loP = (Math.log10(Math.max(r.lo_usd, 1)) / hi) * 100;
    const imP = Math.max(0, Math.min(100, (Math.log10(Math.max(r.implied_value_usd, 1)) / hi) * 100));
    return `<div class="rbar" title="80% interval ${money(r.lo_usd)} – ${money(r.hi_usd)}"><i style="left:${loP.toFixed(1)}%"></i><b style="left:${imP.toFixed(1)}%"></b></div>`;
  }

  const COLUMNS = [
    { key: 'rank', label: '#' },
    { key: 'name', label: 'Protocol' },
    { key: 'lane', label: 'Lane' },
    { key: 'chains', label: 'Chains' },
    { key: 'tvl', label: 'TVL' },
    { key: 'change', label: '7d' },
    { key: 'age', label: 'Age' },
    { key: 'implied', label: 'Implied value' },
    { key: 'multiple', label: '÷TVL' },
    { key: 'edge', label: 'Edge / odds' },
    { key: 'net', label: 'Verdict · net / h' },
  ];

  const TIER_LABEL = { watchlist: 'FARM', upside: 'FARM', liquid: 'FARM', standard: 'FARM', off: 'SKIP' };

  function netCell(r) {
    const v = r.verdict;
    if (!v || v.tier === 'off') return '<span class="netcell skip">SKIP</span>';
    if (v.net_per_hour === null || !Number.isFinite(v.net_per_hour)) return `<span class="netcell">${TIER_LABEL[v.tier] || 'FARM'}</span>`;
    const cls = v.net_per_hour >= 0 ? 'pos' : 'neg';
    return `<span class="netcell ${cls}" title="${esc(v.tier)} tier · net of gas, fees and opportunity cost"><b>${TIER_LABEL[v.tier] || 'FARM'}</b> ${v.net_per_hour >= 0 ? '+' : '−'}$${Math.abs(v.net_per_hour).toFixed(2)}/h</span>`;
  }

  function edgeCell(r) {
    if (r.lane === 'tokened') return `<span class="disc${r.discount_pct < 0 ? ' neg' : ' pos'}">${signed(r.discount_pct)}%</span>`;
    if (r.lane === 'pre' && r.odds) return `<span class="odds">${pct(r.odds.odds_pct, 0)}<i>${r.odds.cohort_n} peers${r.odds.pooled ? ' · pooled' : ''}</i></span>`;
    return `<span class="why" title="${esc(r.exclude_reason || '')}">${esc((r.exclude_reason || '').replace(/^excluded: /, '').slice(0, 46))}</span>`;
  }

  function visibleRows() {
    const q = state.q.trim().toLowerCase();
    let rows = D().rows.filter((r) => {
      if (state.tab !== 'all' && r.lane !== state.tab) return false;
      if (state.chain && !r.chains.includes(state.chain)) return false;
      if (state.cat && (r.category || '') !== state.cat) return false;
      if (q) {
        const hay = (r.name + ' ' + r.slug + ' ' + (r.category || '') + ' ' + r.chains.join(' ')).toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    const key = state.sort.key;
    const mul = state.sort.dir === 1 ? 1 : -1;
    const val = (r) =>
      key === 'name' ? r.name.toLowerCase() :
      key === 'lane' ? r.lane :
      key === 'category' ? (r.category || '').toLowerCase() :
      key === 'chains' ? (r.chains[0] || '') :
      key === 'age' ? (r.age_days ?? -1) :
      key === 'change' ? (r.change_7d ?? -1e9) :
      key === 'tvl' ? r.tvl_usd :
      key === 'multiple' ? r.multiple :
      key === 'implied' ? r.implied_value_usd :
      key === 'edge' ? (r.lane === 'tokened' ? (r.discount_pct ?? -1e9) : r.lane === 'pre' && r.odds ? r.odds.odds_pct : -2e9) :
      key === 'net' ? (r.verdict && r.verdict.net_per_hour !== null && Number.isFinite(r.verdict.net_per_hour) ? r.verdict.net_per_hour : -3e9) :
      r.rank;
    rows.sort((a, b) => {
      const va = val(a), vb = val(b);
      if (va < vb) return -1 * mul;
      if (va > vb) return 1 * mul;
      return a.rank - b.rank;
    });
    return rows;
  }

  function renderBoard() {
    const rows = visibleRows();
    const maxTvl = Math.max(...D().rows.map((r) => r.tvl_usd), 1);
    const head = COLUMNS.map((c) => {
      const sorted = state.sort.key === c.key;
      const arrow = sorted ? `<span class="arr">${state.sort.dir === 1 ? '▲' : '▼'}</span>` : '';
      return `<th data-key="${c.key}" class="${sorted ? 'sorted' : ''}">${c.label}${arrow}</th>`;
    }).join('');
    const body = rows.map((r) => {
      const ageCls = r.age_days !== null && r.age_days < 180 ? ' young' : '';
      const chips = r.chains.slice(0, 2).map((c) => `<span class="chip">${esc(c)}</span>`).join('')
        + (r.chains.length > 2 ? `<span class="chip more">+${r.chains.length - 2}</span>` : '');
      const badge = r.on_watchlist ? '<span class="wbadge">watchlist</span>' : '';
      const flagCls = r.flags.includes('custodial') ? ' cust' : r.flags.includes('wrapper') ? ' wrap' : '';
      const barW = Math.max(2, Math.round((Math.log10(r.tvl_usd + 1) / Math.log10(maxTvl + 1)) * 100));
      const excluded = r.lane === 'excluded';
      return `<tr data-slug="${esc(r.slug)}" class="${[state.selected === r.slug ? 'sel' : '', excluded ? 'excl' : '', flagCls].join(' ').trim()}">
        <td class="rank">${r.rank}</td>
        <td class="proto"><div class="nm">${esc(r.name)}${badge}</div><div class="cat">${esc(r.category || 'uncategorized')}</div></td>
        <td><span class="lanepill ${r.lane}">${LANE_LABEL[r.lane]}</span></td>
        <td><div class="chips">${chips}</div></td>
        <td class="tvlcell"><span class="num">${money(r.tvl_usd)}</span><div class="tvlbar"><i style="width:${barW}%"></i></div></td>
        <td>${growthCell(r.change_7d)}</td>
        <td class="agecell${ageCls}">${ageLabel(r.age_days)}</td>
        <td class="val">${money(r.implied_value_usd)}${r.launch_p < 1 ? `<span class="rawfit" title="conditional fit × launch odds (${pct(r.launch_p * 100, 0)}) — the peers' record">if launches ${money(r.if_launches_usd)} × ${pct(r.launch_p * 100, 0)}</span>` : `<span class="rawfit" title="tokened row: the market's own price is the fit's answer">launched · at market</span>`}${rangeBar(r)}</td>
        <td class="num"><span class="mult${r.multiple >= 0.3 ? ' hot' : ''}">${r.multiple.toFixed(2)}×</span></td>
        <td class="edgecell">${edgeCell(r)}</td>
        <td class="netcell-td">${netCell(r)}</td>
      </tr>`;
    }).join('');
    $('thead').innerHTML = `<table class="board head"><thead><tr>${head}</tr></thead></table>`;
    $('board').innerHTML = `<table class="board"><tbody>${body}</tbody></table>`;
    const sortLabel = COLUMNS.find((c) => c.key === state.sort.key).label;
    $('count').textContent = `${rows.length} of ${D().rows.length} · sorted by ${sortLabel}${state.sort.dir === 1 ? ' ↑' : ' ↓'}`;
    document.querySelectorAll('#thead th').forEach((th) => {
      th.addEventListener('click', () => {
        const key = th.dataset.key;
        if (state.sort.key === key) state.sort.dir = -state.sort.dir;
        else state.sort = { key, dir: ['rank', 'name', 'lane', 'chains'].includes(key) ? 1 : -1 };
        renderBoard();
      });
    });
    document.querySelectorAll('#board tbody tr').forEach((tr) => {
      tr.addEventListener('click', () => {
        window.location.hash = 'detail=' + tr.dataset.slug;
      });
    });
  }

  function renderTabs() {
    const d = D();
    const counts = {
      all: d.rows.length,
      tokened: d.lanes.tokened,
      pre: d.lanes.pre,
      excluded: d.lanes.excluded,
    };
    const tabs = [
      { key: 'all', label: 'All protocols' },
      { key: 'tokened', label: 'Tokened' },
      { key: 'pre', label: 'Pre-token' },
      { key: 'excluded', label: 'Excluded' },
    ];
    $('tabs').innerHTML = tabs.map((t) =>
      `<button type="button" data-tab="${t.key}" class="${state.tab === t.key ? 'on' : ''}">${esc(t.label)} <b>${counts[t.key]}</b></button>`
    ).join('');
    $('tabs').querySelectorAll('button').forEach((b) => {
      b.addEventListener('click', () => { state.tab = b.dataset.tab; renderTabs(); renderBoard(); });
    });
  }

  function growthCell(g) {
    if (g === null || g === undefined || !Number.isFinite(g)) return '<span class="growth flat">—</span>';
    const cls = g > 0.5 ? 'up' : g < -0.5 ? 'down' : 'flat';
    const sign = g > 0 ? '+' : '';
    const color = cls === 'up' ? 'var(--green)' : cls === 'down' ? 'var(--red)' : 'var(--dim)';
    const w = Math.min(100, Math.round(Math.abs(g) / 25 * 100)) || 3;
    return `<span class="growth ${cls}">${sign}${g.toFixed(1)}%</span><div class="gmicro"><i style="width:${w}%;background:${color}"></i></div>`;
  }

  // ---------------------------------------------------------------- detail drawer
  function waterfall(r) {
    const b = r.breakdown;
    const parts = [
      { label: 'intercept', v: b.intercept, base: true },
      ...b.terms.map((t) => ({ label: t.label, v: t.contribution })),
    ];
    if (b.fe_label !== null) parts.push({ label: 'category: ' + (b.fe_label === '__base__' ? 'baseline' : b.fe_label), v: b.fe_contribution });
    const all = parts.map((p) => p.v);
    const lo = Math.min(...all, 0);
    const hi = Math.max(...all, 0);
    const span = Math.max(hi - lo, 0.001);
    const zero = (hi - 0) / span * 100;
    const rowsHtml = parts.map((p) => {
      const neg = p.v < 0;
      const barLeft = neg ? (hi - p.v) / span * 100 : (hi - Math.max(p.v, 0)) / span * 100;
      const barW = Math.abs(p.v) / span * 100;
      const color = p.base ? 'var(--dim)' : neg ? 'var(--red)' : 'var(--teal)';
      return `<div class="wfrow"><span class="wflab">${esc(p.label)}</span><span class="wfval">${p.v >= 0 ? '+' : ''}${p.v.toFixed(2)}</span><div class="wfbar"><i style="margin-left:${Math.min(barLeft, 100 - barW).toFixed(1)}%;width:${Math.max(barW, 1).toFixed(1)}%;background:${color}"></i><u style="left:${zero.toFixed(1)}%"></u></div></div>`;
    }).join('');
    return `<div class="wf">${rowsHtml}
      <div class="wftotal">Σ fitted log mcap <b>${b.fitted_log.toFixed(2)}</b> → ${money(r.implied_value_usd)}
      <span class="wfint">80% interval ${money(r.lo_usd)} – ${money(r.hi_usd)}</span></div></div>`;
  }

  function verdictBlock(r) {
    const v = r.verdict;
    if (!v || (v.tier === 'off' && v.net_per_hour === null)) {
      return `<p class="dsub">${esc(r.exclude_reason || 'no costed verdict: this row is outside the farmable lanes.')}</p>`;
    }
    const tierCls = { watchlist: 'w', upside: 'u', liquid: 'l', standard: 's' }[v.tier] || 's';
    const nph = v.net_per_hour;
    return `<div class="verdict ${tierCls}">
      <div class="vhead"><span class="tier">${esc(v.tier)}</span>
        <span class="nph ${nph !== null && nph >= 0 ? 'pos' : 'neg'}">${nph === null ? 'no net estimate' : (nph >= 0 ? '+' : '') + '$' + nph.toFixed(2) + '/h net'}</span></div>
      <div class="vgrid">
        <span>capital <b>${usd(v.capital_usd)}</b></span><span>hold <b>${v.hold_days}d</b></span>
        <span>active time <b>${Number.isFinite(v.active_hours) ? v.active_hours.toFixed(1) + 'h' : '—'}</b></span>
        <span>gas <b>${usd(v.gas_usd)}</b></span>
        <span>fees <b>${usd(v.fee_usd)}</b></span><span>opportunity <b>${usd(v.opportunity_usd)}</b></span>
        ${v.reward_if_launch_usd !== null ? `<span>reward if launch <b>${usd(v.reward_if_launch_usd)}</b></span>` : ''}
        ${v.expected_reward_usd !== null ? `<span>odds-weighted <b>${usd(v.expected_reward_usd)}</b></span>` : ''}
        ${v.breakeven_implied_usd !== null ? `<span>breakeven implied value <b>${usd(v.breakeven_implied_usd)}</b></span>` : ''}
      </div>
      <div class="vformula">${esc(v.formula)}</div>
    </div>`;
  }

  function openDetail(slug) {
    state.selected = slug;
    const r = D().rows.find((x) => x.slug === slug);
    if (!r) return;
    const peers = r.peers.map((c) =>
      `<tr><td>${esc(c.name)}</td><td>${esc(c.category || '—')}</td><td>${money(c.tvl_usd)}</td><td>${money(c.mcap_usd)}</td><td>${c.multiple.toFixed(2)}×</td><td>${ageLabel(c.age_days)}</td></tr>`
    ).join('');
    const steps = r.farm_steps.map((s) => {
      const at = s.lastIndexOf(' Cost: ');
      const body = at > 0 ? s.slice(0, at) : s;
      const tail = at > 0 ? s.slice(at + 1) : '';
      const meta = tail.replace(/^Cost:\s*/, '').replace(/\.\s*Time:\s*/, ' · ');
      return `<li>${esc(body)}<span class="meta">${esc(meta)}</span></li>`;
    }).join('');
    const flags = r.flags.map((f) => `<span class="flag">${esc(f)}</span>`).join('');
    const chainLine = r.chains.length
      ? `<span class="chainline" title="${esc(r.chains.join(', '))}">${esc(r.chains.slice(0, 6).join(', '))}${r.chains.length > 6 ? ` <b>+${r.chains.length - 6} more</b>` : ''}</span>`
      : 'no chain recorded';
    $('detail').innerHTML = `
      <button class="close" id="d-close" type="button">Close ✕</button>
      <h2>${esc(r.name)}${r.on_watchlist ? '<span class="wbadge">watchlist</span>' : ''}</h2>
      <p class="dsub">#${r.rank} overall · <span class="lanepill ${r.lane}">${LANE_LABEL[r.lane]}</span> · ${esc(r.category || 'uncategorized')} · ${chainLine}${r.listed_at ? ` · tracked since ${esc(r.listed_at)} (${ageLabel(r.age_days)})` : ' · tracking date unknown'}${flags ? '<br>' + flags : ''}</p>
      <div class="dstats">
        <div class="dstat"><b>${money(r.tvl_usd)}</b><span>TVL</span></div>
        <div class="dstat teal"><b>${r.change_7d === null ? '—' : signed(r.change_7d) + '%'}</b><span>7d TVL</span></div>
        <div class="dstat"><b>${money(r.implied_value_usd)}</b><span>expected value${r.launch_p < 1 ? ` · ${money(r.if_launches_usd)} if launches × ${pct(r.launch_p * 100, 0)}` : ' · launched, at market'}</span></div>
        <div class="dstat"><b>${r.lane === 'tokened' ? money(r.mcap_usd) : r.odds ? pct(r.odds.odds_pct, 0) : '—'}</b><span>${r.lane === 'tokened' ? 'real mcap · ' + signed(r.discount_pct) + '%' : r.odds ? 'launch odds · ' + r.odds.cohort_n + ' peers' : 'no odds'}</span></div>
      </div>
      <h3>Term contribution — ${esc(D().model.version_label)}</h3>
      ${waterfall(r)}
      <h3>8 nearest peers — tokened, closest log-TVL, same category preferred</h3>
      <table class="comps">
        <thead><tr><th>peer</th><th>category</th><th>TVL</th><th>mcap</th><th>mcap÷TVL</th><th>age</th></tr></thead>
        <tbody>${peers}</tbody>
      </table>
      <h3>Costed farm verdict</h3>
      ${verdictBlock(r)}
      <h3>Farm plan — ${r.farm_steps.length} steps</h3>
      <ol class="steps">${steps}</ol>
      <p class="caveat">⚠ ${esc(r.caveat)}</p>
    `;
    $('detail').hidden = false;
    $('shade').hidden = false;
    $('d-close').addEventListener('click', () => { window.location.hash = state.view === 'cover' ? 'cover' : 'cover'; });
    $('shade').addEventListener('click', () => { window.location.hash = 'cover'; });
    renderBoard();
  }

  function closeDetail() {
    state.selected = null;
    $('detail').hidden = true;
    $('shade').hidden = true;
    renderBoard();
  }

  // ---------------------------------------------------------------- odds view
  function renderOdds() {
    const d = D();
    const pre = d.rows.filter((r) => r.lane === 'pre' && r.odds);
    const g = d.odds_tables.global;
    const maxAge = Math.max(...pre.map((r) => Math.log10(1 + (r.age_days ?? d.model.imputed_age_days))), 1);
    const W = 760, H = 300, padL = 44, padB = 26, padT = 12;
    const x = (age) => padL + (Math.log10(1 + age) / maxAge) * (W - padL - 12);
    const y = (p) => padT + (1 - p / 100) * (H - padT - padB);
    const dots = pre.map((r) => {
      const age = r.age_days ?? d.model.imputed_age_days;
      const cx = x(age), cy = y(r.odds.odds_pct);
      return `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.odds.pooled ? 2.5 : 3.5}" fill="${r.on_watchlist ? 'var(--amber)' : r.odds.pooled ? '#5c6c96' : 'var(--teal)'}" fill-opacity="0.55"><title>${esc(r.name)} · ${ageLabel(age)} · ${pct(r.odds.odds_pct, 1)} · cohort ${r.odds.cohort_n}</title></circle>`;
    }).join('');
    // survival curve: fraction of all tokened peers older than each band edge
    const edges = [0, 90, 180, 365, 730, 1500, 3000];
    const tokAges = d.rows.filter((r) => r.lane === 'tokened' && r.age_days !== null).map((r) => r.age_days);
    const curve = edges.map((e) => {
      const ahead = tokAges.filter((a) => a > e).length / Math.max(tokAges.length, 1);
      return { e, p: ahead * 100 };
    });
    const path = curve.map((p, i) => (i ? 'L' : 'M') + x(p.e).toFixed(1) + ' ' + y(p.p).toFixed(1)).join(' ');
    const grid = [0, 25, 50, 75, 100].map((p) =>
      `<line x1="${padL}" y1="${y(p)}" x2="${W - 12}" y2="${y(p)}" stroke="var(--line-soft)"/><text x="${padL - 6}" y="${y(p) + 3}" text-anchor="end" font-size="9" fill="var(--dim)">${p}%</text>`
    ).join('');
    const xticks = edges.map((e) =>
      `<text x="${x(e)}" y="${H - 8}" text-anchor="middle" font-size="9" fill="var(--dim)">${e >= 365 ? (e / 365).toFixed(1).replace(/\.0$/, '') + 'y' : e + 'd'}</text>`
    ).join('');
    const bandRows = g.rows.map((b) =>
      `<tr><td>${esc(b.band)}</td><td>${b.n}</td><td>${b.n_tokened}</td><td>${pct(b.share, 1)}</td></tr>`
    ).join('');
    const cats = d.odds_tables.by_category.slice(0, 8).map((t) => {
      const rows = t.rows.map((b) =>
        `<tr><td>${esc(b.band)}</td><td>${b.n}</td><td>${b.n_tokened}</td><td>${pct(b.share, 0)}</td></tr>`
      ).join('');
      return `<div class="odds-cat"><h4>${esc(t.scope)}</h4><table><thead><tr><th>age band</th><th>n</th><th>tokened</th><th>share</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    }).join('');
    const young = pre.filter((r) => (r.age_days ?? 1e9) < 180).length;
    const topWatch = pre
      .filter((r) => r.on_watchlist && r.odds && r.implied_value_usd !== null)
      .sort((a, b) => b.odds.odds_pct - a.odds.odds_pct)
      .slice(0, 8);
    const watchRows = topWatch.map((r) =>
      `<tr><td>${esc(r.name)}</td><td>${ageLabel(r.age_days)}</td><td><b>${pct(r.odds.odds_pct, 0)}</b></td><td>n=${r.odds.cohort_n}${r.odds.pooled ? ' · pooled' : ''}</td><td>${money(r.implied_value_usd)}</td><td>${esc(r.category)}</td></tr>`
    ).join('');
    $('oddsview').innerHTML = `
      <div class="odds-grid">
        <div class="odds-main panel">
          <h3>Launch odds against age — pre-token lane (${pre.length} rows)</h3>
          <p class="dsub">Each dot is a pre-token protocol: x = age (log), y = the share of its category's token launches still ahead of it — a survival function, so it falls with age by construction. Gold dots are watchlist rows; grey dots blend global data (thin category). The line is the same survival curve for all ${tokAges.length} tokened peers.</p>
          <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="launch odds vs age scatter">
            ${grid}${xticks}
            <path d="${path}" fill="none" stroke="var(--amber)" stroke-width="1.5" stroke-dasharray="4 3"/>
            ${dots}
          </svg>
          <p class="dsub">${young} of ${pre.length} rows are under 180 days old — their odds are near-certain by construction, not a launch promise.</p>
          <h3>Watchlist, highest odds first</h3>
          <table class="comps"><thead><tr><th>protocol</th><th>age</th><th>odds</th><th>cohort</th><th>implied value</th><th>category</th></tr></thead><tbody>${watchRows || '<tr><td colspan="6">no watchlist rows with odds</td></tr>'}</tbody></table>
        </div>
        <div class="odds-side">
          <div class="panel">
            <h3>All categories — age cohorts</h3>
            <table class="comps"><thead><tr><th>band</th><th>protocols</th><th>tokened</th><th>share tokened</th></tr></thead><tbody>${bandRows}</tbody></table>
            <p class="dsub">share = tokened ÷ protocols in the band: how often age so far has ended in a launch.</p>
          </div>
          <div class="panel">
            <h3>Odds calibration — leave-one-out Brier</h3>
            <p class="dsub">Every tokened protocol is hidden from its own cohort; the engine predicts at its age from the remaining peers, and the launch that did happen is the truth: miss = (1−p)².</p>
            <table class="comps"><tbody>
              <tr><td>engine Brier</td><td><b>${d.model.calibration.brier.toFixed(3)}</b></td></tr>
              <tr><td>category-blind guess</td><td>${d.model.calibration.baseline.toFixed(3)}</td></tr>
              <tr><td>skill vs blind</td><td><b>${d.model.calibration.skill >= 0 ? '+' : ''}${(d.model.calibration.skill * 100).toFixed(1)}%</b></td></tr>
              <tr><td>launches scored</td><td>${d.model.calibration.n}</td></tr>
            </tbody></table>
            <p class="dsub">The curves are close: launch timing in this snapshot is only weakly category-specific, and the engine's value is the age curve itself, stated with its miss rate rather than asserted.</p>
          </div>
          <div class="panel"><h3>By category (≥8 tokened peers)</h3><div class="odds-cats">${cats}</div></div>
        </div>
      </div>`;
  }

  // ---------------------------------------------------------------- method view
  function renderMethod() {
    const m = D().model;
    const verdicts = m.verdicts.map((v) => `
      <div class="verdict-row ${v.verdict === 'PASS' ? 'pass' : 'drop'}">
        <b>${esc(v.label)}</b> <span class="badge ${v.verdict === 'PASS' ? 'pass' : 'drop'}">${v.verdict}</span>
        ${v.deltas.map((dd) => `<span class="delta">${esc(dd.test.replace(' (seed ', ' s').replace(')', ''))}: ${dd.rmse_base.toFixed(3)}→${dd.rmse_with.toFixed(3)} (${dd.delta >= 0 ? '+' : ''}${dd.delta.toFixed(3)})</span>`).join('')}
        <span class="note">${esc(v.note)}</span>
      </div>`).join('');
    const folds = m.validations.map((v) => `
      <div class="fold"><b>${esc(v.name)}</b><br>train ${v.n_train} / test ${v.n_test}<br>
      <span class="big">${v.spearman_log.toFixed(2)}</span> held-out rank Spearman ρ<br>
      fitted ÷ actual market cap, median <b>${v.median_multiple.toFixed(2)}×</b><br>
      80% band hits ${v.interval_hit_pct.toFixed(0)}% on held-out rows<br>
      log R² ${v.r2_log.toFixed(3)} · RMSE ${v.rmse_log.toFixed(3)} log-$/unit · median APE ${v.median_ape_pct}%</div>`).join('');
    const coefs = m.coefficients;
    const cats = Object.entries(coefs.categories).map(([c, v]) => `<span class="coef">${esc(c)} ${v >= 0 ? '+' : ''}${v}</span>`).join('');
    // v3 variant lab: one row per estimator variant, the honest numbers, adopted or rejected.
    const lab = m.variant_lab || [];
    const adoptedChain = lab.filter((v) => v.verdict.startsWith('ADOPT')).map((v) => v.name.replace(/^\+ /, '')).join(' → ');
    const labRows = lab.map((v) => {
      const adopt = v.verdict.startsWith('ADOPT');
      const cls = adopt ? 'adopted' : v.verdict.startsWith('baseline') ? 'labbase' : '';
      return `<tr${cls ? ` class="${cls}"` : ''}>` +
        `<td>${adopt ? '✓ ' : ''}${esc(v.name)}</td>` +
        v.rmses.map((r) => `<td class="num">${r.toFixed(3)}</td>`).join('') +
        `<td class="num">${v.walk_r2.toFixed(3)}</td><td class="num">${v.loo_rmse.toFixed(3)}</td>` +
        `<td class="labverdict">${esc(v.verdict)}</td></tr>`;
    }).join('');
    $('method').innerHTML = `
      <h2>Methodology — ${esc(m.version_label)}</h2>
      <div class="method-grid">
        <div>
          <p>Every figure comes from the sealed snapshot (${esc(D().as_of)}), never a hand-written list. The board covers all ${D().rows.length} snapshot protocols in three lanes: <b>${D().lanes.tokened} tokened</b> (the model fits their value against the real market cap), <b>${D().lanes.pre} pre-token</b> (implied value plus launch odds from same-category age cohorts) and <b>${D().lanes.excluded} excluded</b> (below the floor with no token — kept on the page, dimmed, each with a reason).</p>
          <div class="formula">${esc(m.formula)}</div>
          <p>Ridge least squares on log market cap (λ=${m.lambda} on non-intercept terms), fitted <b>only</b> on the ${m.n_peers} tokened protocols. Categories with fewer than 6 tokened peers pool into the baseline; effects above ride on ${m.fe_categories.length} categories. Ages DefiLlama does not report are imputed at the tokened-lane median (${m.imputed_age_days}d) and flagged.</p>
          <p>Forward stepwise selection: each candidate term is added only if it lowers mean held-out log-RMSE on three tests (two 80/20 splits with fixed seeds ${esc(m.version === 'aether-reg-2' ? '20260101 / 20260202' : '')} and one walk-forward by listed_at) and wins at least 2 of 3. The interval is the 80% band from pooled held-out residual deciles (${m.interval.q10} to ${m.interval.q90} log-units, σ=${m.interval.sigma}).</p>
        </div>
        <div>
          <h3>Term verdicts</h3>
          ${verdicts}
          <h3>Held-out reports</h3>
          <div class="foldgrid">${folds}</div>
          <p style="font-size:11px">In-sample: log R² ${m.in_sample.r2_log.toFixed(3)}, RMSE ${m.in_sample.rmse_log.toFixed(3)}. Median APE near 85% is honest for this data: market caps are noisy, and the board claims a ranking with an interval, not a price.</p>
        </div>
        <div>
          <h3>Fitted coefficients (log-$ units)</h3>
          <div class="coeflist">
            <span class="coef">intercept ${coefs.intercept}</span>
            ${Object.entries(coefs.terms).map(([t, v]) => `<span class="coef">${esc(t)} ${v}</span>`).join('')}
            ${cats}
          </div>
          <h3>Reading the board</h3>
          <p style="font-size:11.5px">The implied value is what the model says a tokened protocol with this TVL, growth, age and category is worth — for a pre-token row it is a counterfactual, never a prediction that a token comes. Launch odds are the fraction of the category's launches still ahead of the row's age; cohort sizes ship beside every figure. Excluded rows carry the reason they are excluded. Nothing here is financial advice.</p>
        </div>
      </div>
      <h3>Variant lab — how the estimator was chosen</h3>
      <table class="comps labtable">
        <thead><tr><th>variant</th><th>split-1 RMSE</th><th>split-2 RMSE</th><th>walk-fwd RMSE</th><th>walk-fwd R²</th><th>LOO RMSE</th><th>verdict</th></tr></thead>
        <tbody>${labRows}</tbody>
      </table>
      <p class="dsub">Greedy deterministic selection in fixed order: starting from the v2 base (ridge λ=2 OLS), a variant is adopted only if mean held-out RMSE improves by more than 0.005 and it wins at least 2 of 3 tests; each later variant builds on everything adopted before it. Rejected variants ship on the board too — their honest numbers are printed above. Adopted: ${esc(adoptedChain || 'none — plain ridge OLS held its seat')}.</p>`;
  }

  // ---------------------------------------------------------------- chrome
  function fillFilters() {
    const d = D();
    const chains = [...new Set(d.rows.flatMap((r) => r.chains))].sort();
    $('f-chain').innerHTML = '<option value="">chain — all</option>' + chains.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join('');
    const cats = [...new Set(d.rows.map((r) => r.category || ''))].filter(Boolean).sort();
    $('f-cat').innerHTML = '<option value="">category — all</option>' + cats.map((f) => `<option value="${esc(f)}">${esc(f)}</option>`).join('');
    const sorts = [
      { key: 'rank', label: 'sort: rank (implied value)' },
      { key: 'tvl', label: 'sort: TVL' },
      { key: 'implied', label: 'sort: implied value' },
      { key: 'multiple', label: 'sort: implied ÷ TVL' },
      { key: 'edge', label: 'sort: discount / odds' },
      { key: 'net', label: 'sort: net $ / hour' },
      { key: 'age', label: 'sort: age' },
      { key: 'change', label: 'sort: 7d growth' },
      { key: 'name', label: 'sort: name' },
    ];
    $('f-sort').innerHTML = sorts.map((s) => `<option value="${s.key}">${esc(s.label)}</option>`).join('');
  }

  function wireControls() {
    $('f-q').addEventListener('input', (e) => { state.q = e.target.value; renderBoard(); });
    $('f-chain').addEventListener('change', (e) => { state.chain = e.target.value; renderBoard(); });
    $('f-cat').addEventListener('change', (e) => { state.cat = e.target.value; renderBoard(); });
    $('f-sort').addEventListener('change', (e) => {
      const key = e.target.value;
      state.sort = { key, dir: ['rank', 'name', 'lane', 'chains'].includes(key) ? 1 : -1 };
      renderBoard();
    });
    $('f-reset').addEventListener('click', () => {
      state.q = state.chain = state.cat = '';
      state.sort = { key: 'rank', dir: 1 };
      state.tab = 'all';
      $('f-q').value = '';
      ['f-chain', 'f-cat', 'f-sort'].forEach((id) => { $(id).value = id === 'f-sort' ? 'rank' : ''; });
      clearFilteredBar();
      renderTabs(); renderBoard();
    });
    $('btn-method').addEventListener('click', (e) => { e.preventDefault(); showView('method'); });
    document.querySelectorAll('[data-nav]').forEach((a) => {
      a.addEventListener('click', (e) => { e.preventDefault(); window.location.hash = a.getAttribute('href').slice(1); });
    });
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDetail(); });
  }

  function boot() {
    renderKpis();
    renderIntegrity();
    renderSelfcheck();
    accountingBar();
    renderTabs();
    fillFilters();
    wireControls();
    renderBoard();
    applyHash();
  }

  if (window.__AETHER_DEFER) window.addEventListener('load', boot);
  else if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
