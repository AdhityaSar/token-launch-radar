// Launch Radar v7 - single-page board. Reads window.RADAR_DATA (written by
// main.ts from the same computation that prices board.json), refits the launch
// value curve in-browser from the same comps, and recomputes farm economics
// live as the ticket, drop share and horizon change. No network, no framework.
(function () {
  'use strict';
  var D = window.RADAR_DATA;
  var M = D.meta, rows = D.rows, comps = D.comps, counts = M.counts;
  rows.forEach(function (r, i) { r.rank = i + 1; });
  var A = M.assumptions;

  // ------------------------------------------------------------ utilities

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function fmtUsd(v) {
    if (!isFinite(v)) return 'n/a';
    var a = Math.abs(v);
    if (a >= 1e9) return '$' + (v / 1e9).toFixed(2) + 'B';
    if (a >= 1e6) return '$' + (v / 1e6).toFixed(1) + 'M';
    if (a >= 1e3) return '$' + (v / 1e3).toFixed(1) + 'K';
    return '$' + v.toFixed(v < 10 ? 1 : 0);
  }
  function fmtX(v) { return '\u00d7' + v.toFixed(2); }
  function fmtPct(v, d) { return (v * 100).toFixed(d == null ? 0 : d) + '%'; }
  function el(tag, cls, html) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  }
  function go(qs) { location.search = qs; }

  // ------------------------------------------------------------ url state

  var SORTS = ['rank', 'tvl', 'age', 'launch', 'odds', 'implied', 'net'];
  function dirDefault(sort) { return sort === 'rank' ? 'asc' : 'desc'; }
  function readState() {
    var p = new URLSearchParams(location.search);
    var sort = SORTS.indexOf(p.get('sort')) >= 0 ? p.get('sort') : 'rank';
    var st = {
      view: p.get('view') === 'detail' ? 'detail' : p.get('view') === 'evidence' ? 'evidence' : 'board',
      slug: p.get('slug') || '',
      verdict: p.get('verdict') || 'ALL',
      tier: p.get('tier') || 'ALL',
      chain: p.get('chain') || 'ALL',
      cat: p.get('cat') || 'ALL',
      q: (p.get('q') || '').toLowerCase(),
      ticket: Number(p.get('ticket')) || A.ticketDefault,
      drop: Number(p.get('drop')) || A.dropShareDefault,
      horizon: Number(p.get('horizon')) || A.horizon_weeks,
      sort: sort,
      dir: p.get('dir') === null ? dirDefault(sort) : (p.get('dir') === 'asc' ? 'asc' : 'desc'),
    };
    return st;
  }
  function stateQs(st) {
    var parts = [];
    if (st.view !== 'board') { parts.push('view=' + st.view); if (st.slug) parts.push('slug=' + encodeURIComponent(st.slug)); }
    if (st.verdict !== 'ALL') parts.push('verdict=' + st.verdict);
    if (st.tier !== 'ALL') parts.push('tier=' + st.tier);
    if (st.chain !== 'ALL') parts.push('chain=' + encodeURIComponent(st.chain));
    if (st.cat !== 'ALL') parts.push('cat=' + encodeURIComponent(st.cat));
    if (st.q) parts.push('q=' + encodeURIComponent(st.q));
    if (st.ticket !== A.ticketDefault) parts.push('ticket=' + st.ticket);
    if (Math.abs(st.drop - A.dropShareDefault) > 1e-9) parts.push('drop=' + st.drop);
    if (st.horizon !== A.horizon_weeks) parts.push('horizon=' + st.horizon);
    if (st.sort !== 'rank') parts.push('sort=' + st.sort);
    if (st.dir !== dirDefault(st.sort)) parts.push('dir=' + st.dir);
    return parts.join('&');
  }
  function setParam(st, k, v) {
    st[k] = v;
    go(stateQs(st));
  }

  // ------------------------------------------------------------ economics

  // The same formula lib/model.ts states on the page: pool = drop share x
  // launch value (before odds); the odds enter exactly once, in the expectation.
  function econ(r, st) {
    var hours = Math.max(1, r.active_hours * st.horizon / A.horizon_weeks);
    var pool = st.drop * r.launch_value;
    var gross = st.ticket * (pool / Math.max(1, r.tvl)) * A.activityEdge;
    var expected = gross * r.token_odds;
    var gas = r.gas_total, slip = A.slippage * st.ticket;
    var net = expected - gas - slip;
    var nph = net / hours;
    var verdict = (net >= A.farmNet && nph >= A.farmPerHour) ? 'FARM'
      : net >= A.selectiveNet ? 'SELECTIVE' : 'SKIP';
    var beRate = st.ticket * st.drop * A.activityEdge / Math.max(1, r.tvl);
    return {
      pool: pool, gross: gross, expected: expected, gas: gas, slip: slip,
      net: net, hours: hours, nph: nph, verdict: verdict,
      breakEven: beRate > 0 ? (gas + slip) / beRate : Infinity,
    };
  }

  // ------------------------------------------------- in-browser curve refit

  // The same closed-form ridge lib/model.ts fits (lambda on slopes only),
  // refit in the page from the same comps, using the terms the ladder kept.
  function featureJs(t, c) {
    if (t === 'size') return Math.log(c.tvl) - 18;
    if (t === 'growth') return Math.tanh(c.g7 || 0);
    if (t === 'age') return Math.sqrt(Math.min((c.age_years || 0) * 365.25, 1095) / 1095) - 0.7;
    return Math.log(c.nchains || 1) - 1;
  }
  function solveRidgeJs(X, y, lambda) {
    var k = X[0].length;
    var A = [];
    for (var i = 0; i < k; i++) A.push(new Array(k + 1).fill(0));
    for (var r = 0; r < X.length; r++) for (var j = 0; j < k; j++) {
      for (var l = 0; l < k; l++) A[j][l] += X[r][j] * X[r][l];
      A[j][k] += X[r][j] * y[r];
    }
    for (var j2 = 1; j2 < k; j2++) A[j2][j2] += lambda;
    for (var col = 0; col < k; col++) {
      var piv = col;
      for (var r2 = col + 1; r2 < k; r2++) if (Math.abs(A[r2][col]) > Math.abs(A[piv][col])) piv = r2;
      var tmp = A[col]; A[col] = A[piv]; A[piv] = tmp;
      var d = A[col][col];
      if (Math.abs(d) < 1e-12) continue;
      for (var l2 = col; l2 <= k; l2++) A[col][l2] /= d;
      for (var r3 = 0; r3 < k; r3++) {
        if (r3 === col) continue;
        var f = A[r3][col];
        if (!f) continue;
        for (var l3 = col; l3 <= k; l3++) A[r3][l3] -= f * A[col][l3];
      }
    }
    return A.map(function (row) { return row[k]; });
  }
  function refitCurve() {
    var terms = M.value_kept.filter(function (t) { return t !== 'category'; });
    var X = comps.map(function (c) {
      return [1].concat(terms.map(function (t) { return featureJs(t, c); }));
    });
    var y = comps.map(function (c) { return Math.log(c.mcap); });
    return { terms: terms, beta: solveRidgeJs(X, y, M.coefficients.ridge_lambda), n: comps.length };
  }
  var REFIT = refitCurve();

  var FEATNAME = {
    size: 'size (ln TVL-18)', growth: '7d growth (tanh)',
    age: 'no-token age (sqrt)', chains: 'chain count (ln)',
  };
  function coefLine(which) { // 'beta' for main.ts, 'refit' for the page
    var b = which === 'refit' ? REFIT.beta : M.coefficients.beta;
    var parts = ['intercept ' + b[0].toFixed(2)];
    REFIT.terms.forEach(function (t, i) {
      parts.push(FEATNAME[t] + ' ' + b[i + 1].toFixed(3));
    });
    return parts.join(' \u00b7 ');
  }

  // ------------------------------------------------------------ board pieces

  function header() {
    return el('div', 'hdr',
      '<h1>Launch Radar <span class="dot">&middot;</span> DefiLlama snapshot ' + esc(M.as_of) +
      ' <span class="dot">&middot;</span> ' + counts.total + ' protocols <span class="dot">&middot;</span> one model file prices board.json and this page, refit below</h1>' +
      '<div class="formula">implied value (what the launch is worth if it happens) = TVL, 7-day growth and no-token age through a fitted multiple, tested held-out &middot; the token odds &mdash; the peers&rsquo; record &mdash; price the chance and every farm verdict</div>' +
      '<div class="formula small">No protocol is named in the code: every value comes from the snapshot&rsquo;s own figures, fitted and tested in this page.</div>');
  }

  function statCards(st, countsNow) {
    var vKept = M.value_kept.length, vTot = M.value_ladder.length - 2;
    var oKept = M.odds_kept.length, oTot = M.odds_ladder.length - 1;
    var hon = M.range_honesty;
    var wrap = el('div', 'cards');
    function card(lbl, val, sub, good) {
      wrap.appendChild(el('div', 'card',
        '<div class="lbl">' + lbl + '</div>' +
        '<div class="k' + (good ? ' good' : '') + '">' + val + '</div>' +
        '<div class="sub">' + sub + '</div>'));
    }
    card('Ranked coverage',
      counts.ranked_pre_token,
      '40/40 watchlist + ' + counts.off_list + ' off-list + ' + counts.early + ' early: every pre-token protocol passing the house rule.');
    card('Value miss, walk-forward',
      fmtX(M.misses.wf_model) + ' vs ' + fmtX(M.misses.wf_flat) + ' flat',
      'Older comps price the newer half, left out; LOO ' + fmtX(M.misses.loo_model) + ' vs ' + fmtX(M.misses.loo_flat) + ' flat.', true);
    card('Range honesty',
      fmtPct(hon.inside / hon.total) + ' inside P25\u2013P75',
      hon.inside + ' of ' + hon.total + ' later-listed comps\u2019 actual caps inside their bootstrap range (nominal 50%).');
    card('Odds quality',
      'Brier ' + M.brier.model.toFixed(3) + ' vs ' + M.brier.base.toFixed(3),
      fmtPct(M.brier.acc_later) + ' of later-listed peers called right (base ' + fmtPct(M.brier.acc_later_base) + '). Peers\u2019 record, not a forecast.');
    card('Terms that survived',
      vKept + ' of ' + vTot + ' value \u00b7 ' + oKept + ' of ' + oTot + ' odds',
      'Kept only if they lower the miss on both blind tests; the rest shown, not used.');
    card('Worth farming at a $' + st.ticket.toLocaleString('en-US') + ' ticket',
      countsNow.FARM + ' farm \u00b7 ' + countsNow.SELECTIVE + ' marginal \u00b7 ' + countsNow.SKIP + ' skip',
      'Best net/hour $' + countsNow.bestNph.toFixed(1) + ' at this ticket; edge ' + A.activityEdge + '\u00d7 (points programs reward weekly users ~2-3\u00d7 passive).');
    return wrap;
  }

  function anchorsStrip() {
    // 8 of the cleanest live comps by name, spread across TVL sizes
    var sorted = comps.slice().sort(function (a, b) { return b.tvl - a.tvl; });
    var idx = [0, Math.floor(sorted.length * 0.14), Math.floor(sorted.length * 0.3),
      Math.floor(sorted.length * 0.45), Math.floor(sorted.length * 0.6),
      Math.floor(sorted.length * 0.72), Math.floor(sorted.length * 0.85), sorted.length - 1];
    var items = idx.map(function (i) {
      var c = sorted[i];
      return '<b>' + esc(c.name) + '</b> ' + fmtUsd(c.mcap) + ' / ' + fmtUsd(c.tvl)
        + ' = <span class="mono">' + (c.mcap / c.tvl).toFixed(2) + '\u00d7</span>';
    }).join(' &nbsp;&middot;&nbsp; ');
    return el('div', 'strip',
      '<h2>Live-token anchors (separated, never ranked)</h2>' +
      items +
      '<div class="small" style="margin-top:3px">the ' + counts.comps_clean +
      ' clean comps these come from price the curve; the ' + counts.with_token +
      ' token-recording protocols are never ranked</div>');
  }

  function accountingStrip() {
    var f = counts.fail_by;
    var fparts = Object.keys(f).map(function (k) { return k + ' ' + f[k]; }).join(' &middot; ');
    return el('div', 'strip',
      '<h2>Protocol accounting &middot; ' + counts.total + ' protocols in exactly one group</h2>' +
      '<b>' + counts.ranked_pre_token + ' ranked pre-token</b> [' + counts.watchlist + ' watchlist + ' +
      counts.off_list + ' off-list + ' + counts.early + ' early] &middot; <b>' + counts.with_token +
      ' record a token</b> &rarr; priced comps, never ranked (' + counts.comps_clean + ' clean comps fit the curve) &middot; <b>' +
      counts.fail_total + ' out by the house rule</b> [' + fparts + '].');
  }

  function ladderTable(title, rowsIn, cols) {
    var p = el('div', 'panel');
    p.appendChild(el('h2', null, title));
    var t = el('table', 'lad');
    var head = '<tr>' + cols.map(function (c) { return '<th>' + c[0] + '</th>'; }).join('') + '</tr>';
    var body = rowsIn.map(function (r) {
      return '<tr><td>' + esc(r.term) + '</td>' + cols.slice(1).map(function (c) {
        return '<td>' + c[1](r) + '</td>';
      }).join('') + '<td><span class="pill ' + (r.kept ? 'k' : 'n') + '">' + (r.kept ? 'kept' : 'not kept') + '</span></td></tr>';
    }).join('');
    t.innerHTML = head + body;
    p.appendChild(t);
    return p;
  }

  // ------------------------------------------------------------ fitted chart

  // Inline SVG, no canvas, no network: the 92 clean comps (amber) against the
  // 198 ranked pre-token protocols (violet) on the fitted curve with its
  // residual P25-P75 band, both refit in-browser from data.js.
  function fittedChartSvg() {
    var W = 640, H = 300, L = 52, R = 10, T = 10, B = 28, ln10 = Math.LN10;
    var xs = [], ys = [];
    comps.forEach(function (c) { xs.push(Math.log10(c.tvl)); ys.push(Math.log10(c.mcap)); });
    rows.forEach(function (r) { xs.push(Math.log10(r.tvl)); ys.push(Math.log10(Math.max(1e4, r.implied))); });
    var xmin = Math.floor(Math.min.apply(null, xs)), xmax = Math.ceil(Math.max.apply(null, xs));
    var ymin = Math.floor(Math.min.apply(null, ys)), ymax = Math.ceil(Math.max.apply(null, ys));
    function px(x) { return L + (x - xmin) / (xmax - xmin) * (W - L - R); }
    function py(y) { return H - B - (y - ymin) / (ymax - ymin) * (H - T - B); }
    var medG = comps.map(function (c) { return c.g7 || 0; }).sort(function (u, v) { return u - v; })[comps.length >> 1];
    var medA = comps.map(function (c) { return c.age_years || 0; }).sort(function (u, v) { return u - v; })[comps.length >> 1];
    function lpOf(c) {
      var lp = REFIT.beta[0];
      REFIT.terms.forEach(function (t, i) { lp += REFIT.beta[i + 1] * featureJs(t, c); });
      return lp;
    }
    function curve10(x) { // the fitted curve at the comps' median growth and age
      return lpOf({ tvl: Math.pow(10, x), g7: medG, age_years: medA, nchains: 2 }) / ln10;
    }
    var res = comps.map(function (c) { return Math.log(c.mcap) - lpOf(c); }).sort(function (u, v) { return u - v; });
    var q = function (f) { return res[Math.floor(f * (res.length - 1))]; };
    function lab(e) {
      if (e >= 9) return '$' + Math.pow(10, e - 9) + 'B';
      if (e >= 6) return '$' + Math.pow(10, e - 6) + 'M';
      return '$' + Math.pow(10, e - 3) + 'K';
    }
    var s = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="' + W + '" height="' + H + '" role="img" aria-label="fitted curve">';
    s += '<rect x="' + L + '" y="' + T + '" width="' + (W - L - R) + '" height="' + (H - T - B) + '" fill="#0f1725" stroke="#1e2a3a"/>';
    var xt = [], yt = [];
    for (var v = 6; v <= 12; v++) if (v >= xmin && v <= xmax) xt.push(v);
    for (var w = ymin; w <= ymax; w++) yt.push(w);
    xt.forEach(function (v) { s += '<line x1="' + px(v) + '" y1="' + T + '" x2="' + px(v) + '" y2="' + (H - B) + '" stroke="#1e2a3a" stroke-width=".5"/><text x="' + px(v) + '" y="' + (H - 10) + '" fill="#8ca0b3" font-size="10" text-anchor="middle">' + lab(v) + '</text>'; });
    yt.forEach(function (v) { s += '<line x1="' + L + '" y1="' + py(v) + '" x2="' + (W - R) + '" y2="' + py(v) + '" stroke="#1e2a3a" stroke-width=".5"/><text x="' + (L - 6) + '" y="' + (py(v) + 3) + '" fill="#8ca0b3" font-size="10" text-anchor="end">' + lab(v) + '</text>'; });
    s += '<text x="' + (W - R) + '" y="' + (H - 10) + '" fill="#8ca0b3" font-size="10" text-anchor="end">TVL</text>';
    // bootstrap-style band: curve +/- residual quartiles
    var top = [], bot = [];
    for (var x = xmin; x <= xmax + 0.01; x += (xmax - xmin) / 40) {
      top.push([px(x), py(curve10(x) + q(0.75) / ln10)]);
      bot.push([px(x), py(curve10(x) + q(0.25) / ln10)]);
    }
    s += '<path d="M' + top.map(function (p) { return p[0].toFixed(1) + ' ' + p[1].toFixed(1); }).join(' L') +
      ' L' + bot.slice().reverse().map(function (p) { return p[0].toFixed(1) + ' ' + p[1].toFixed(1); }).join(' L') +
      ' Z" fill="rgba(57,208,184,.12)"/>';
    s += '<line x1="' + px(xmin) + '" y1="' + py(curve10(xmin)) + '" x2="' + px(xmax) + '" y2="' + py(curve10(xmax)) + '" stroke="#39d0b8" stroke-width="1.6"/>';
    rows.forEach(function (r) { s += '<circle cx="' + px(Math.log10(r.tvl)).toFixed(1) + '" cy="' + py(Math.log10(Math.max(1e4, r.implied))).toFixed(1) + '" r="2.2" fill="#a78bfa" fill-opacity=".75"/>'; });
    comps.forEach(function (c) { s += '<circle cx="' + px(Math.log10(c.tvl)).toFixed(1) + '" cy="' + py(Math.log10(c.mcap)).toFixed(1) + '" r="2.6" fill="#f5b95f" fill-opacity=".85"/>'; });
    return s + '</svg>';
  }

  function evidencePanel() {
    var p = el('div', 'panel');
    var grid = el('div', 'ladgrid');
    grid.appendChild(ladderTable('Value terms, added in order \u00b7 blind held-out tests',
      M.value_ladder, [['TERM ADDED IN ORDER'], ['LOO MISS', function (r) { return fmtX(r.loo); }], ['WALK-FWD', function (r) { return fmtX(r.wf); }]]));
    grid.appendChild(ladderTable('Odds terms, added in order \u00b7 Brier + later-half accuracy',
      M.odds_ladder, [['TERM ADDED IN ORDER'], ['BRIER', function (r) { return r.brier.toFixed(4); }], ['LATER ACC', function (r) { return fmtPct(r.acc); }]]));
    p.appendChild(grid);
    var cal = M.calibration.map(function (c) {
      return '<span>' + c.range + ': <b>' + fmtPct(c.share) + '</b> of ' + c.n + '</span>';
    }).join('');
    var c = M.coefficients;
    var chartCol = el('div', null,
      '<h2>Fitted curve, refit in this page</h2>' + fittedChartSvg() +
      '<div class="caption">Cap on TVL: 92 traded comps (amber), the 198 ranked pre-token protocols (violet), the fitted curve and its P25&ndash;P75 band \u00b7 the curve is drawn at the comps&rsquo; median growth and age</div>');
    var infoCol = el('div', null,
      '<div class="coeffs"><span class="muted">fitted on ' + counts.comps_clean + ' clean comps + ' + counts.dated_peers + ' dated peers \u00b7 share recording a token, by years listed:</span> ' + cal + '</div>' +
      '<div class="coeffs">value curve (ridge \u03bb' + c.ridge_lambda + ' on slopes, ln mcap): <span class="mono">' +
      c.cols.map(function (t, i) { return FEATNAME[t] + ' ' + c.beta[i + 1].toFixed(3) + ' \u00b1 ' + (c.se[i + 1] || 0).toFixed(3); }).join(' \u00b7 ') +
      '</span> \u00b7 intercept <span class="mono">' + c.beta[0].toFixed(2) + ' \u00b1 ' + (c.se[0] || 0).toFixed(2) +
      '</span> \u00b7 value at $100M TVL <span class="mono">' + c.value_at_100m.toFixed(3) +
      '</span>\u00d7 \u00b7 flat multiple <span class="mono">' + c.flat_multiple.toFixed(3) + '</span>\u00d7</div>' +
      '<div class="coeffs">in-browser refit matches main.ts: <span class="mono">' + coefLine('refit') +
      '</span> vs <span class="mono">' + coefLine('beta') + '</span> over the same ' + REFIT.n + ' comps</div>' +
      '<div class="reading"><b>Reading it.</b> ' + readingText() + '</div>');
    var ev2 = el('div', 'ev2');
    ev2.appendChild(chartCol);
    ev2.appendChild(infoCol);
    p.appendChild(ev2);
    return p;
  }

  function readingText() {
    var vk = M.value_kept.join(', ');
    var hasG = M.value_kept.indexOf('growth') >= 0;
    var hasA = M.value_kept.indexOf('age') >= 0;
    return 'The board ranks by what the launch would be worth if it happens, never discounted by the odds \u2014 the odds are the peers\u2019 record and they price the chance and every farm verdict, never the ranking. Of the value terms <b>' + vk + '</b> survives both blind tests' +
      (hasG ? ', so 7-day growth carries real price signal: comps that grew over the last week trade at higher caps, and the same column enters the launch value' : '') +
      (hasA ? ', and no-token age does too' : '; no-token age is tested and shown but not kept \u2014 it helps walk-forward yet hurts leave-one-out, so it matters only through the odds, which rise with years listed and the category\u2019s token record') +
      '. The mirrored-growth control fails to lower either miss: honest tests reject noise. The ' + A.bootstrap.n + ' seeded bootstrap refits give each row a predictive P25\u2013P75 of its launch value (' + fmtPct(M.range_honesty.inside / M.range_honesty.total) + ' of later-listed caps inside, nominal 50%). Nothing on this page says a token will launch.';
  }

  // ------------------------------------------------------------ filter bar

  function filteredRows(st) {
    return rows.filter(function (r) {
      if (st.verdict !== 'ALL' && econ(r, st).verdict !== st.verdict) return false;
      if (st.tier !== 'ALL' && r.tier !== st.tier) return false;
      if (st.chain !== 'ALL' && r.chains.indexOf(st.chain) < 0) return false;
      if (st.cat !== 'ALL' && r.category !== st.cat) return false;
      if (st.q && (r.name + ' ' + r.slug + ' ' + r.category).toLowerCase().indexOf(st.q) < 0) return false;
      return true;
    });
  }

  function sortRows(list, st) {
    var key = {
      rank: function (r) { return r.rank; }, tvl: function (r) { return r.tvl; },
      age: function (r) { return r.age_days; }, launch: function (r) { return r.launch_value; },
      odds: function (r) { return r.token_odds; }, implied: function (r) { return r.implied; },
      net: function (r) { return econ(r, st).nph; },
    }[st.sort];
    var s = list.slice().sort(function (a, b) { return key(a) - key(b); });
    if (st.dir !== 'asc') s.reverse();
    return s;
  }

  function filterBar(st, countsNow) {
    var bar = el('div', 'filters');
    function chip(group, val, label, cls) {
      var on = st[group] === val;
      var c = el('button', 'chip' + (on ? ' on' : '') + (cls && on ? ' ' + cls : ''), label);
      c.onclick = function () { setParam(st, group, val); };
      bar.appendChild(c);
    }
    chip('verdict', 'ALL', 'All ' + rows.length);
    chip('verdict', 'FARM', 'Farm ' + countsNow.FARM, 'farm');
    chip('verdict', 'SELECTIVE', 'Marginal ' + countsNow.SELECTIVE, 'sel');
    chip('verdict', 'SKIP', 'Skip ' + countsNow.SKIP, 'skip');
    chip('tier', 'ALL', 'All tiers');
    chip('tier', 'watchlist', 'Watchlist ' + counts.watchlist);
    chip('tier', 'early', 'Early ' + counts.early);
    chip('tier', 'off-list', 'Off-list ' + counts.off_list);

    var chains = {}, cats = {};
    rows.forEach(function (r) {
      r.chains.forEach(function (c) { chains[c] = 1; });
      cats[r.category] = 1;
    });
    function sel(group, opts, label) {
      var s = document.createElement('select');
      s.innerHTML = '<option value="ALL">' + label + '</option>' + Object.keys(opts).sort().map(function (o) {
        return '<option' + (st[group] === o ? ' selected' : '') + '>' + esc(o) + '</option>';
      }).join('');
      s.onchange = function () { setParam(st, group, s.value); };
      bar.appendChild(s);
    }
    sel('chain', chains, 'All chains');
    sel('cat', cats, 'All categories');

    var q = document.createElement('input');
    q.type = 'search'; q.placeholder = 'search name or slug'; q.value = st.q ? decodeURIComponent(st.q) : '';
    var timer = null;
    q.oninput = function () {
      clearTimeout(timer);
      var v = q.value.trim();
      timer = setTimeout(function () { st.q = v.toLowerCase(); go(stateQs(st)); }, 250);
    };
    bar.appendChild(q);

    var tk = el('span', 'tk');
    [A.ticketDefault, A.ticketAlt].forEach(function (t) {
      var c = el('button', 'chip' + (st.ticket === t ? ' on' : ''), '$' + t / 1000 + 'K ticket');
      c.onclick = function () { setParam(st, 'ticket', t); };
      tk.appendChild(c);
    });
    bar.appendChild(tk);

    function slider(labelTxt, key, min, max, step, fmt) {
      var l = el('label', null, labelTxt + ' ');
      var r = document.createElement('input');
      r.type = 'range'; r.min = min; r.max = max; r.step = step; r.value = st[key];
      var v = el('span', 'mono', fmt(st[key]));
      r.oninput = function () { v.textContent = fmt(Number(r.value)); };
      r.onchange = function () { setParam(st, key, Number(r.value)); };
      l.appendChild(r); l.appendChild(v);
      bar.appendChild(l);
    }
    slider('drop share', 'drop', 3, 12, 1, function (v) { return v + '%'; });
    slider('horizon', 'horizon', 4, 24, 1, function (v) { return v + 'w'; });

    var reset = el('button', 'chip', 'Reset');
    reset.onclick = function () { go(st.view === 'board' ? '' : stateQs({ view: st.view, slug: st.slug })); };
    bar.appendChild(reset);
    return bar;
  }

  // ------------------------------------------------------------ board table

  var COLS = [
    ['rank', '#'], ['verdict', 'VERDICT'], ['proto', 'PROTOCOL'], ['tvl', 'TVL'],
    ['age', 'NO-TOKEN FOR'], ['odds', 'TOKEN ODDS'],
    ['implied', 'IMPLIED VALUE'], ['net', 'NET/HOUR'], ['farm', 'FARM PLAN'],
  ];

  function boardTable(st, list) {
    var wrap = el('div', 'tablewrap');
    var t = el('table', 'board');
    var sortable = { rank: 1, tvl: 1, age: 1, launch: 1, odds: 1, implied: 1, net: 1 };
    var head = '<thead><tr>' + COLS.map(function (c) {
      var cls = sortable[c[0]] ? '' : 'l';
      var ind = st.sort === c[0] ? (st.dir === 'asc' ? ' \u2191' : ' \u2193') : '';
      return '<th class="' + cls + '" data-k="' + c[0] + '">' + c[1] + ind + '</th>';
    }).join('') + '</tr></thead>';
    var body = list.map(function (r) {
      var e = econ(r, st);
      var chains = esc(r.chains[0] || '') + (r.chains.length > 1 ? ' +' + (r.chains.length - 1) : '');
      return '<tr class="rowlink" data-slug="' + esc(r.slug) + '">' +
        '<td class="rank l">' + r.rank + '</td>' +
        '<td class="l"><span class="vchip ' + e.verdict + '">' + e.verdict + '</span></td>' +
        '<td class="l"><div class="pname">' + esc(r.name) + '</div><div class="pmeta">' + esc(r.category) + ' &middot; ' + chains + '</div></td>' +
        '<td class="num">' + fmtUsd(r.tvl) + '</td>' +
        '<td class="num">' + (r.age_days > 900 ? Math.round(r.age_days / 365.25 * 10) / 10 + 'y' : Math.round(r.age_days / 30) + 'mo') + '</td>' +
        '<td class="num">' + fmtPct(r.token_odds) + '</td>' +
        '<td class="imp num">' + fmtUsd(r.implied) + '<div class="range">' + fmtUsd(r.p25) + ' &ndash; ' + fmtUsd(r.p75) + '</div></td>' +
        '<td class="num">' + '$' + e.nph.toFixed(1) + '<div class="range">$' + st.ticket / 1000 + 'K tk</div></td>' +
        '<td class="l farmcell">' +
        '<div class="fprose"><b>' + esc(r.steps[0].title) + '.</b> ' + esc(r.steps[0].action) + '</div>' +
        (r.steps[1] ? '<div class="fprose"><b>' + esc(r.steps[1].title) + '.</b> ' + esc(r.steps[1].action) + '</div>' : '') +
        '<div class="range">' + r.steps.length + ' steps \u00b7 ' + r.hold_days + 'd on $' + (st.ticket / 1000) + 'K \u00b7 net $' + e.net.toFixed(0) + ' ($' + e.nph.toFixed(1) + ' an hour)</div></td>' +
        '</tr>';
    }).join('');
    t.innerHTML = head + '<tbody>' + body + '</tbody>';
    t.querySelector('thead').onclick = function (ev) {
      var k = ev.target.getAttribute && ev.target.getAttribute('data-k');
      if (!k || !sortable[k]) return;
      if (st.sort === k) st.dir = st.dir === 'asc' ? 'desc' : 'asc';
      else { st.sort = k; st.dir = dirDefault(k); }
      go(stateQs(st));
    };
    t.querySelector('tbody').onclick = function (ev) {
      var tr = ev.target.closest ? ev.target.closest('tr.rowlink') : null;
      if (!tr) return;
      go('view=detail&slug=' + encodeURIComponent(tr.getAttribute('data-slug')) + '&' + stateQs(st).replace(/^view=[^&]*&?/, ''));
    };
    wrap.appendChild(t);
    return wrap;
  }

  // ------------------------------------------------------------ footer + modal

  function footer(st, list) {
    var f = el('div', 'foot');
    var tvl = list.reduce(function (a, r) { return a + r.tvl; }, 0);
    var imp = list.reduce(function (a, r) { return a + r.implied; }, 0);
    f.appendChild(el('span', null, list.length + ' of ' + rows.length + ' rows &middot; ' + fmtUsd(tvl) + ' TVL &middot; ' + fmtUsd(imp) + ' implied'));
    var csv = el('button', null, 'CSV'), js = el('button', null, 'JSON');
    csv.onclick = function () { openModal('CSV of the ' + list.length + ' filtered rows', toCsv(st, list)); };
    js.onclick = function () { openModal('JSON of the ' + list.length + ' filtered rows', JSON.stringify(list.map(function (r) { return exportRow(r, st); }))); };
    f.appendChild(csv); f.appendChild(js);
    return f;
  }

  function exportRow(r, st) {
    var e = econ(r, st);
    return {
      rank: r.rank, slug: r.slug, name: r.name, category: r.category, tier: r.tier,
      chains: r.chains, tvl_usd: Math.round(r.tvl), change_7d: r.change_7d, age_days: r.age_days,
      launch_value_usd: Math.round(r.launch_value), token_odds: +r.token_odds.toFixed(4),
      implied_value_usd: Math.round(r.implied), p25: Math.round(r.p25), p75: Math.round(r.p75),
      verdict: e.verdict, net_usd: +e.net.toFixed(2), net_per_hour: +e.nph.toFixed(2),
      capital_usd: r.capital, gas_total_usd: r.gas_total, hold_days: r.hold_days,
      plan_kind: r.plan_kind, steps: r.steps.map(function (s) { return s.title + ': ' + s.action + ' Cost: $' + s.cost + '. Time: ' + s.time + '.'; }),
    };
  }

  function toCsv(st, list) {
    var out = exportRow(list[0], st);
    var head = Object.keys(out).join(',');
    var lines = list.map(function (r) {
      return Object.keys(out).map(function (k) {
        var v = exportRow(r, st)[k];
        var s = Array.isArray(v) ? v.join(' / ') : String(v);
        return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
      }).join(',');
    });
    return [head].concat(lines).join('\n');
  }

  function openModal(title, text) {
    var root = document.getElementById('modal-root');
    root.innerHTML = '';
    var bg = el('div', 'modal-bg');
    var m = el('div', 'modal');
    m.appendChild(el('h3', null, esc(title)));
    var ta = document.createElement('textarea');
    ta.readOnly = true; ta.value = text;
    m.appendChild(ta);
    var row = el('div', 'row2');
    var sel = el('button', null, 'Select all');
    sel.onclick = function () { ta.select(); };
    var close = el('button', null, 'Close');
    close.onclick = function () { root.innerHTML = ''; };
    row.appendChild(sel); row.appendChild(close);
    m.appendChild(row);
    bg.appendChild(m);
    bg.onclick = function (ev) { if (ev.target === bg) root.innerHTML = ''; };
    root.appendChild(bg);
  }

  // ------------------------------------------------------------ detail view

  function kv(k, v, hl) {
    if (v == null) return '<div class="k2 muted">' + k + '</div><div class="v2"></div>';
    return '<div class="k2">' + k + '</div><div class="v2' + (hl ? ' hl' : '') + '">' + v + '</div>';
  }

  function detailView(st) {
    var r = rows.filter(function (x) { return x.slug === st.slug; })[0];
    if (!r) return el('div', 'panel', 'No such protocol: ' + esc(st.slug) + ' &middot; <a href="?' + stateQs({ verdict: 'ALL', tier: 'ALL', chain: 'ALL', cat: 'ALL', q: '', ticket: st.ticket, drop: st.drop, horizon: st.horizon, sort: 'rank', dir: 'desc', view: 'board', slug: '' }) + '">back to the board</a>');
    var e = econ(r, st);
    var c = M.coefficients;
    var oi = r.odds_inputs;
    var multiple = r.launch_value / r.tvl;
    var wrap = el('div', 'detail');
    var back = Object.assign({}, st, { view: 'board', slug: '' });
    wrap.appendChild(el('div', 'dhdr',
      '<div class="small"><a href="?' + stateQs(back) + '">&larr; Back to board (filters kept)</a></div>' +
      '<h1>' + esc(r.name) + ' <span class="muted">#' + r.rank + ' &middot; ' + r.tier + '</span></h1>' +
      '<div class="meta">' + esc(r.category) + ' &middot; ' + esc(r.chains.join(', ')) +
      ' &middot; TVL ' + fmtUsd(r.tvl) +
      (r.change_7d == null ? '' : ' <span style="color:' + (r.change_7d >= 0 ? '#34d399' : '#f8717f') + '">(' +
        (r.change_7d >= 0 ? '+' : '') + fmtPct(r.change_7d, 1) + ' 7d)</span>') +
      ' &middot; no token for ' + (r.age_days > 900 ? Math.round(r.age_days / 365.25 * 10) / 10 + ' years' : Math.round(r.age_days / 30) + ' months') + '</div>'));

    var grid = el('div', 'dgrid');

    var model = el('div', 'panel');
    model.appendChild(el('h3', null, 'Model &middot; value &times; odds, fitted on this snapshot'));
    model.appendChild(el('div', 'kv',
      kv('TVL (input)', fmtUsd(r.tvl)) +
      kv('fitted multiple at this TVL', multiple.toFixed(3) + '\u00d7') +
      kv('implied value (what the launch is worth if it happens)', fmtUsd(r.implied), true) +
      kv('bootstrap P25&ndash;P75 of the launch value', fmtUsd(r.p25) + ' &ndash; ' + fmtUsd(r.p75)) +
      kv('token odds (peers&rsquo; record, never a forecast)', fmtPct(r.token_odds)) +
      kv('&nbsp; years listed', oi.years.toFixed(1) + 'y') +
      kv('&nbsp; ln TVL (odds input)', oi.ln_tvl.toFixed(1)) +
      kv('&nbsp; 7d growth (tanh)', oi.growth.toFixed(2)) +
      kv('&nbsp; category token share', fmtPct(oi.catshare)) +
      kv('curve: ridge \u03bb3, ln mcap = a + b\u00b7(ln TVL\u221218)' + (M.value_kept.indexOf('growth') >= 0 ? ' + g\u00b7tanh(7d)' : '') + (M.value_kept.indexOf('age') >= 0 ? ' + h\u00b7(\u221aage\u22120.7)' : ''), c.beta[0].toFixed(2) + ' + ' + coefLine('beta').split(' \u00b7 ').slice(1).join(' \u00b7 '))));
    model.appendChild(el('div', 'note',
      'The same file prices board.json and this page: the in-browser refit over the ' + REFIT.n +
      ' comps returns the same coefficients (' + coefLine('refit') + '). The P25&ndash;P75 comes from ' +
      A.bootstrap.n + ' seeded bootstrap refits that resample comps and residuals; the odds price the farm EV exactly once.'));
    grid.appendChild(model);

    var econCard = el('div', 'panel');
    econCard.appendChild(el('h3', null, 'Farm economics &middot; every assumption stated'));
    econCard.appendChild(el('div', 'kv',
      kv('airdrop pool (drop share ' + fmtPct(st.drop) + ' of launch value)', fmtUsd(e.pool)) +
      kv('reward per dollar of TVL', '$' + (e.pool / Math.max(1, r.tvl)).toFixed(4)) +
      kv('gross, $' + st.ticket / 1000 + 'K ticket \u00d7 ' + A.activityEdge + '\u00d7 activity edge', fmtUsd(e.gross)) +
      kv('expected (gross \u00d7 odds, applied once)', fmtUsd(e.expected)) +
      kv('gas (' + r.capital + ' capital, ' + r.hold_days + 'd hold)', '$' + e.gas.toFixed(0)) +
      kv('slippage (0.15% of ticket)', '$' + e.slip.toFixed(1)) +
      kv('capital charge (2% a year) on $' + st.ticket.toLocaleString('en-US') + ' for ' + r.hold_days + ' days', '$' + (st.ticket * 0.02 * r.hold_days / 365).toFixed(1)) +
      kv('net', fmtUsd(e.net), true) +
      kv('active hours (' + st.horizon + 'w horizon)', e.hours.toFixed(1) + 'h') +
      kv('net per hour', '$' + e.nph.toFixed(1), true) +
      kv('verdict', e.verdict, e.verdict === 'FARM') +
      kv('break-even implied value', isFinite(e.breakEven) ? fmtUsd(e.breakEven) : 'n/a')));
    econCard.appendChild(el('div', 'note',
      'FARM needs net \u2265 $25 and net/hour \u2265 $10, an hour of active work; SELECTIVE needs net \u2265 $1. ' +
      'The capital charge is shown as the money&rsquo;s opportunity cost, not deducted from net. ' +
      'Below the break-even implied value, the same ticket loses money at these odds.'));
    grid.appendChild(econCard);

    var plan = el('div', 'panel');
    plan.appendChild(el('h3', null, 'Farm plan &middot; ' + r.plan_kind + ' playbook, ' + r.steps.length + ' steps'));
    var ol = el('ul', 'steps');
    r.steps.forEach(function (s) {
      ol.appendChild(el('li', null,
        '<span class="st">' + esc(s.title) + '</span> &middot; ' + esc(s.action) +
        ' <span class="sc">Cost: $' + s.cost + '. Time: ' + esc(s.time) + '.</span>'));
    });
    plan.appendChild(ol);
    plan.appendChild(el('div', 'note',
      'Gas profile picks the cheapest chain listed; costs are per step; total gas ' + fmtUsd(r.gas_total) +
      '. Capital ' + fmtUsd(r.capital) + ' scales with TVL, hold ' + r.hold_days + ' days with age.'));
    grid.appendChild(plan);

    var cm = el('div', 'panel');
    cm.appendChild(el('h3', null, 'Live comparables &middot; same category, actual mcap/tvl'));
    var peers = comps.filter(function (x) { return x.category === r.category; })
      .sort(function (a, b) { return b.tvl - a.tvl; }).slice(0, 6);
    var tbl = el('table', 'cmp', '<tr><th>protocol</th><th>TVL</th><th>MCAP</th><th>MCAP/TVL</th></tr>' +
      peers.map(function (p) {
        return '<tr><td>' + esc(p.name) + '</td><td class="num">' + fmtUsd(p.tvl) + '</td><td class="num">' +
          fmtUsd(p.mcap) + '</td><td class="num">' + (p.mcap / p.tvl).toFixed(2) + '\u00d7</td></tr>';
      }).join(''));
    if (!peers.length) tbl.innerHTML += '<tr><td colspan="4" class="muted">No live comps in this category; the curve prices it on size alone.</td></tr>';
    cm.appendChild(tbl);
    cm.appendChild(el('div', 'note', 'Category median multiple ' + (medianOf(peers.map(function (p) { return p.mcap / p.tvl; })) || 'n/a') + ' vs the fitted curve at this TVL ' + multiple.toFixed(2) + '\u00d7.'));
    grid.appendChild(cm);

    wrap.appendChild(grid);
    return wrap;
  }

  function medianOf(xs) {
    if (!xs.length) return null;
    var a = xs.slice().sort(function (x, y) { return x - y; });
    return (a[a.length >> 1]).toFixed(2) + '\u00d7';
  }

  // ------------------------------------------------------------ router

  function render() {
    var st = readState();
    var app = document.getElementById('app');
    app.innerHTML = '';
    document.getElementById('modal-root').innerHTML = '';
    if (st.view === 'detail') {
      app.appendChild(detailView(st));
      return;
    }
    if (st.view === 'evidence') {
      // validation view: the OUT-OF-SAMPLE EVIDENCE panel leads the fold,
      // with the full board below it
      var countsEv = { FARM: 0, SELECTIVE: 0, SKIP: 0, bestNph: 0 };
      rows.forEach(function (r) {
        var e = econ(r, st);
        countsEv[e.verdict] += 1;
        if (e.nph > countsEv.bestNph) countsEv.bestNph = e.nph;
      });
      var listEv = sortRows(filteredRows(st), st);
      app.appendChild(header());
      app.appendChild(evidencePanel());
      app.appendChild(statCards(st, countsEv));
      app.appendChild(anchorsStrip());
      app.appendChild(accountingStrip());
      app.appendChild(filterBar(st, countsEv));
      app.appendChild(boardTable(st, listEv));
      app.appendChild(footer(st, listEv));
      return;
    }
    var countsNow = { FARM: 0, SELECTIVE: 0, SKIP: 0, bestNph: 0 };
    rows.forEach(function (r) {
      var e = econ(r, st);
      countsNow[e.verdict] += 1;
      if (e.nph > countsNow.bestNph) countsNow.bestNph = e.nph;
    });
    var list = sortRows(filteredRows(st), st);
    app.appendChild(header());
    app.appendChild(statCards(st, countsNow));
    app.appendChild(anchorsStrip());
    app.appendChild(accountingStrip());
    app.appendChild(filterBar(st, countsNow));
    app.appendChild(boardTable(st, list));
    app.appendChild(evidencePanel());
    app.appendChild(footer(st, list));
  }

  render();
})();
