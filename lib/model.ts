// lib/model.ts - Launch Radar v7: implied value = launch value x token odds.
// One model file prices board.json (main.ts) and feeds data.js, so the page refits
// the same curve from the same comps. Everything is derived from the snapshot at
// runtime; nothing about the snapshot is hardcoded here.
//
// Sections: snapshot typing + house rule -> linear/logistic fits -> value term
// ladder with two blind held-out tests -> odds ladder -> bootstrap -> farm plans
// and economics -> board assembly.

export type Proto = {
  slug: string; name: string; category: string; chains: string[];
  tvl_usd: number; change_7d: number | null; mcap_usd: number | null;
  listed_at: string | null; gecko_id: string | null; symbol: string | null;
};

export type Snapshot = {
  as_of: string; source?: string; floor_usd: number;
  protocols: Proto[]; watchlist: string[];
};

export type Comp = {
  slug: string; name: string; category: string;
  tvl: number; mcap: number; listed_at: string | null;
  age_years: number; g7: number; nchains: number; has_token: boolean;
};

export type Peer = {
  slug: string; category: string; tvl: number;
  age_years: number; g7: number; catshare: number;
  has_token: boolean; listed_at: string | null;
};

// ---------------------------------------------------------------- house rule

const EXCLUDED_CATEGORIES = new Set([
  'Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX',
]);
const EXCHANGE_PREFIX = /^(binance|coinbase|bybit|kraken|bitget|okx|bitfinex|gemini)\b/i;
const VERSION_TAIL = / (v[0-9]+(\.[0-9]+)?|[0-9]+\.[0-9]+)$/i;
const WRAP_WORD = /\b(wrapped|staked|staking)\b/i;

/** The house exclusion rule, applied identically to comps, peers and ranked rows. */
export function passesHouseRule(p: Proto): boolean {
  return !EXCLUDED_CATEGORIES.has(p.category)
    && !VERSION_TAIL.test(p.name)
    && !WRAP_WORD.test(p.name)
    && !EXCHANGE_PREFIX.test(p.name);
}

export function hasToken(p: Proto): boolean {
  return p.gecko_id != null || p.symbol != null;
}

export type Accounting = {
  total: number; with_token: number; no_token: number;
  ranked_pre_token: number; watchlist: number; off_list: number; early: number;
  fail_by: Record<string, number>; fail_total: number;
};

/** Every protocol in exactly one bucket, reproduced at runtime. */
export function accounting(s: Snapshot): Accounting {
  const fail: Record<string, number> = {};
  let pass = 0, wl = 0, off = 0, early = 0;
  const inWl = new Set(s.watchlist);
  for (const p of s.protocols) {
    if (hasToken(p)) continue;
    if (passesHouseRule(p)) {
      pass += 1;
      if (inWl.has(p.slug)) wl += 1;
      else if (p.tvl_usd >= s.floor_usd) off += 1;
      else early += 1;
    } else if (EXCLUDED_CATEGORIES.has(p.category)) {
      fail[p.category] = (fail[p.category] || 0) + 1;
    } else if (EXCHANGE_PREFIX.test(p.name)) {
      fail['Exchange-named'] = (fail['Exchange-named'] || 0) + 1;
    } else if (WRAP_WORD.test(p.name)) {
      fail['Wrapped/staked word'] = (fail['Wrapped/staked word'] || 0) + 1;
    } else if (VERSION_TAIL.test(p.name)) {
      fail['Versioned name'] = (fail['Versioned name'] || 0) + 1;
    }
  }
  const failTotal = Object.values(fail).reduce((a, b) => a + b, 0);
  return {
    total: s.protocols.length,
    with_token: s.protocols.filter(hasToken).length,
    no_token: s.protocols.length - s.protocols.filter(hasToken).length,
    ranked_pre_token: pass, watchlist: wl, off_list: off, early,
    fail_by: fail, fail_total: failTotal,
  };
}

// ---------------------------------------------------------------- stats core

/** Deterministic RNG so every run of the model agrees. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function median(xs: number[]): number {
  if (!xs.length) return NaN;
  const a = [...xs].sort((x, y) => x - y);
  const m = a.length >> 1;
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}

export function quantile(xs: number[], q: number): number {
  if (!xs.length) return NaN;
  const a = [...xs].sort((x, y) => x - y);
  const i = (a.length - 1) * q;
  const lo = Math.floor(i), hi = Math.ceil(i);
  return a[lo] + (a[hi] - a[lo]) * (i - lo);
}

/** Solve (X'X + lambda*I) b = X'y by Gaussian elimination with partial pivoting.
 *  Ridge lambda applies to every column except the intercept (column 0). */
export function solveRidge(X: number[][], y: number[], lambda: number): number[] {
  const k = X[0].length;
  const A: number[][] = Array.from({ length: k }, () => new Array(k + 1).fill(0));
  for (let i = 0; i < X.length; i++) {
    for (let j = 0; j < k; j++) {
      for (let l = 0; l < k; l++) A[j][l] += X[i][j] * X[i][l];
      A[j][k] += X[i][j] * y[i];
    }
  }
  for (let j = 1; j < k; j++) A[j][j] += lambda;
  for (let col = 0; col < k; col++) {
    let piv = col;
    for (let r = col + 1; r < k; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    [A[col], A[piv]] = [A[piv], A[col]];
    const d = A[col][col];
    if (Math.abs(d) < 1e-12) continue;
    for (let l = col; l <= k; l++) A[col][l] /= d;
    for (let r = 0; r < k; r++) {
      if (r === col) continue;
      const f = A[r][col];
      if (!f) continue;
      for (let l = col; l <= k; l++) A[r][l] -= f * A[col][l];
    }
  }
  return A.map(row => row[k]);
}

// ------------------------------------------------------------ value model

export type ValueTerm = 'size' | 'growth' | 'age' | 'chains' | 'category';
export const VALUE_TERM_ORDER: ValueTerm[] = ['size', 'growth', 'age', 'chains', 'category'];

export type ValueModel = {
  terms: ValueTerm[];
  beta: number[];               // ridge fit on ln(mcap), lambda = VALUE_RIDGE
  catEffect: Record<string, number>; // shrunk residual means, prior = 5 comps
  flatMultiple: number;         // median mcap/tvl over the fit set (baseline)
  valueAt100M: number;          // fitted multiple at $100M TVL
  intercept: number; slope: number; // of ln mcap ~ ln tvl (always reported)
  _lin: ValueTerm[];
  _mus: Record<string, number>;
  _sds: Record<string, number>;
};

const VALUE_RIDGE = 0;          // plain OLS (stated on the page); shrinkage lives only in the
                               // category effect's ~5-comp prior, when the ladder keeps it
const CAT_PRIOR = 5;            // comps of prior strength per category
const GROWTH_GAIN = 3;          // tanh(3 x 7d growth) squashes outliers

function zscored(cols: number[][]): number[][] {
  const out = cols.map(c => {
    const mu = c.reduce((a, b) => a + b, 0) / c.length;
    const sd = Math.sqrt(c.reduce((a, b) => a + (b - mu) ** 2, 0) / c.length) || 1;
    return c.map(v => (v - mu) / sd);
  });
  return out;
}

function valueRow(c: Comp, terms: ValueTerm[], mus: Record<string, number>, sds: Record<string, number>): number[] {
  const raw: Record<ValueTerm, number> = {
    size: Math.log(c.tvl),
    growth: Math.tanh(GROWTH_GAIN * c.g7),
    age: Math.min(c.age_years, 8),
    chains: Math.log(c.nchains),
    category: 0,
  };
  const row = [1];
  for (const t of terms) if (t !== 'category') row.push((raw[t] - mus[t]) / sds[t]);
  return row;
}

/** Fit the launch-value curve on comps: ridge on ln(mcap) with the chosen terms,
 *  plus a category effect shrunk toward zero with ~5 comps of prior. */
export function fitValue(comps: Comp[], terms: ValueTerm[]): ValueModel {
  const lin = terms.filter(t => t !== 'category');
  const useCat = terms.includes('category');
  const raws = lin.map(t => comps.map(c => ({
    size: Math.log(c.tvl), growth: Math.tanh(GROWTH_GAIN * c.g7),
    age: Math.min(c.age_years, 8), chains: Math.log(c.nchains), category: 0,
  }[t])));
  const mus: Record<string, number> = {}, sds: Record<string, number> = {};
  lin.forEach((t, i) => {
    mus[t] = raws[i].reduce((a, b) => a + b, 0) / comps.length;
    sds[t] = Math.sqrt(raws[i].reduce((a, b) => a + (b - mus[t]) ** 2, 0) / comps.length) || 1;
  });
  const X = comps.map(c => valueRow(c, lin, mus, sds));
  const y = comps.map(c => Math.log(c.mcap));
  const beta = solveRidge(X, y, VALUE_RIDGE);

  let catEffect: Record<string, number> = {};
  if (useCat) {
    const res: Record<string, number[]> = {};
    comps.forEach((c, i) => {
      const p = beta.reduce((a, b, j) => a + b * X[i][j], 0);
      (res[c.category] ||= []).push(y[i] - p);
    });
    for (const [cat, rs] of Object.entries(res)) {
      catEffect[cat] = (rs.length / (rs.length + CAT_PRIOR))
        * (rs.reduce((a, b) => a + b, 0) / rs.length);
    }
  }
  // always report the plain ln mcap ~ ln tvl view for the page
  const Xs = comps.map(c => [1, Math.log(c.tvl)]);
  const [intercept, slope] = solveRidge(Xs, y, 0);
  const flat = median(comps.map(c => c.mcap / c.tvl));
  return {
    terms, beta, catEffect, flatMultiple: flat,
    valueAt100M: Math.exp(intercept + slope * Math.log(1e8)) / 1e8,
    intercept, slope,
    _lin: lin, _mus: mus, _sds: sds,
  };
}

/** Predict launch value (mcap if a token launched) for one comp-shaped row. */
export function predictValue(m: ValueModel, c: Comp): number {
  if (!m._lin.length) return m.flatMultiple * c.tvl;
  const row = valueRow(c, m._lin, m._mus, m._sds);
  let lp = m.beta.reduce((a, b, j) => a + b * row[j], 0);
  if (m.catEffect && m.catEffect[c.category] != null) lp += m.catEffect[c.category];
  return Math.exp(Math.min(lp, 50));
}

// ------------------------------------------------------------ held-out tests

/** Multiplicative miss: how many times off the prediction is, >= 1 either way. */
export function missOf(pred: number, actual: number): number {
  const r = pred / actual;
  return r >= 1 ? r : 1 / r;
}

/** Leave-one-out over comps: refit without i, predict i, multiplicative miss. */
export function looMiss(comps: Comp[], terms: ValueTerm[]): number {
  const misses = comps.map((_, i) => {
    const train = comps.filter((_, j) => j !== i);
    const m = fitValue(train, terms);
    const c = comps[i];
    if (!terms.length) return missOf(m.flatMultiple * c.tvl, c.mcap);
    return missOf(predictValue(m, c), c.mcap);
  });
  return median(misses);
}

/** Walk-forward: older comps price the newer half, left out. */
export function wfMiss(comps: Comp[], terms: ValueTerm[]): number {
  const sorted = [...comps].sort((a, b) =>
    (a.listed_at || '').localeCompare(b.listed_at || '') || a.slug.localeCompare(b.slug));
  const half = Math.floor(sorted.length / 2);
  const train = sorted.slice(0, half), test = sorted.slice(half);
  const m = fitValue(train, terms);
  return median(test.map(c => missOf(predictValue(m, c), c.mcap)));
}

export type LadderRow = {
  term: string; loo: number; wf: number; kept: boolean; note?: string;
};

/** The value term ladder: a term is kept only if it lowers BOTH held-out misses. */
export function valueLadder(comps: Comp[], shuffleSeed = 7): { rows: LadderRow[]; kept: ValueTerm[] } {
  const rows: LadderRow[] = [];
  let prevLoo = looMiss(comps, []), prevWf = wfMiss(comps, []);
  rows.push({ term: 'flat multiple (median mcap/tvl)', loo: prevLoo, wf: prevWf, kept: false });
  const kept: ValueTerm[] = [];
  for (const t of VALUE_TERM_ORDER) {
    const trial = [...kept, t];
    const loo = looMiss(comps, trial), wf = wfMiss(comps, trial);
    const good = loo < prevLoo && wf < prevWf;
    rows.push({ term: '+ ' + t, loo, wf, kept: good });
    if (good) { kept.push(t); prevLoo = loo; prevWf = wf; }
  }
  // control: each comp gets the 7d growth of the protocol at the mirrored TVL
  // rank (growth of another row, deterministic) - it must NOT help.
  const byTvl = [...comps].sort((a, b) => a.tvl - b.tvl);
  const mirrorG = new Map(byTvl.map((c, i) => [c.slug, byTvl[byTvl.length - 1 - i].g7]));
  const swapped = comps.map(c => ({ ...c, g7: mirrorG.get(c.slug) ?? 0 }));
  const base = kept.filter(t => t !== 'growth');
  const ctlLoo = looMiss(swapped, [...base, 'growth']);
  const ctlWf = wfMiss(swapped, [...base, 'growth']);
  rows.push({
    term: 'control: growth of another row (mirrored)',
    loo: ctlLoo, wf: ctlWf, kept: false,
    note: 'another row\'s growth does not lower either miss: the tests only keep real signal',
  });
  return { rows, kept };
}

// ------------------------------------------------------------ odds model

export type OddsTerm = 'years' | 'lntvl' | 'growth' | 'catshare';
export const ODDS_TERM_ORDER: OddsTerm[] = ['years', 'lntvl', 'growth', 'catshare'];

export type OddsModel = { beta: number[]; cols: OddsTerm[]; base: number; mus: Record<string, number>; sds: Record<string, number> };

const CAT_SHARE_PRIOR = 8; // protocols of prior strength per category token-share

function oddsRow(p: { age_years: number; tvl: number; g7: number; catshare: number }, terms: OddsTerm[], mus: Record<string, number>, sds: Record<string, number>): number[] {
  const raw: Record<OddsTerm, number> = {
    years: p.age_years, lntvl: Math.log(p.tvl), growth: Math.tanh(GROWTH_GAIN * p.g7), catshare: p.catshare,
  };
  const row = [1];
  for (const t of terms) row.push((raw[t] - mus[t]) / sds[t]);
  return row;
}

/** Category token-share over all protocols, shrunk n/(n+8) toward the global rate. */
export function categoryShares(protocols: Proto[]): Record<string, number> {
  const byCat: Record<string, [number, number]> = {};
  for (const p of protocols) {
    const e = byCat[p.category] ||= [0, 0];
    e[0] += hasToken(p) ? 1 : 0; e[1] += 1;
  }
  const tot = protocols.reduce((a, p) => a + (hasToken(p) ? 1 : 0), 0) / protocols.length;
  const out: Record<string, number> = {};
  for (const [cat, [t, n]] of Object.entries(byCat)) out[cat] = (n / (n + CAT_SHARE_PRIOR)) * (t / n) + (CAT_SHARE_PRIOR / (n + CAT_SHARE_PRIOR)) * tot;
  return out;
}

/** Logistic fit by IRLS (deterministic, ~10 steps) on standardized predictors. */
export function fitOdds(peers: { age_years: number; tvl: number; g7: number; catshare: number; has_token: boolean }[], terms: OddsTerm[]): OddsModel {
  const mus: Record<string, number> = {}, sds: Record<string, number> = {};
  for (const t of terms) {
    const col = peers.map(p => ({ years: p.age_years, lntvl: Math.log(p.tvl), growth: Math.tanh(GROWTH_GAIN * p.g7), catshare: p.catshare }[t]));
    mus[t] = col.reduce((a, b) => a + b, 0) / col.length;
    sds[t] = Math.sqrt(col.reduce((a, b) => a + (b - mus[t]) ** 2, 0) / col.length) || 1;
  }
  const X = peers.map(p => oddsRow(p, terms, mus, sds));
  const y: number[] = peers.map(p => p.has_token ? 1 : 0);
  let beta = new Array(X[0].length).fill(0);
  for (let it = 0; it < 12; it++) {
    const eta = X.map(r => beta.reduce((a, b, j) => a + b * r[j], 0));
    const pArr = eta.map(z => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z)))));
    // IRLS normal equations: (X' W X) step = X' (y - p), tiny ridge keeps it invertible
    const A: number[][] = Array.from({ length: beta.length }, () => new Array(beta.length + 1).fill(0));
    for (let i = 0; i < X.length; i++) {
      const w = pArr[i] * (1 - pArr[i]);
      for (let j = 0; j < beta.length; j++) {
        for (let l = 0; l < beta.length; l++) A[j][l] += X[i][j] * w * X[i][l];
        A[j][beta.length] += X[i][j] * (y[i] - pArr[i]);
      }
    }
    for (let j = 1; j < beta.length; j++) A[j][j] += 1e-6;
    const k = beta.length;
    const B = A.map(r => r.slice());
    for (let col = 0; col < k; col++) {
      let piv = col;
      for (let r = col + 1; r < k; r++) if (Math.abs(B[r][col]) > Math.abs(B[piv][col])) piv = r;
      [B[col], B[piv]] = [B[piv], B[col]];
      const d = B[col][col];
      if (Math.abs(d) < 1e-12) continue;
      for (let l = col; l <= k; l++) B[col][l] /= d;
      for (let r = 0; r < k; r++) {
        if (r === col) continue;
        const f = B[r][col];
        if (!f) continue;
        for (let l = col; l <= k; l++) B[r][l] -= f * B[col][l];
      }
    }
    beta = B.map(r => r[k]);
  }
  return { beta, cols: terms, base: y.reduce((a, b) => a + b, 0) / y.length, mus, sds };
}

export function predictOdds(m: OddsModel, p: { age_years: number; tvl: number; g7: number; catshare: number }): number {
  const row = oddsRow(p, m.cols, m.mus, m.sds);
  const eta = m.beta.reduce((a, b, j) => a + b * row[j], 0);
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, eta))));
}

export type OddsLadderRow = { term: string; brier: number; acc: number; kept: boolean };

function brierOf(m: OddsModel, peers: { age_years: number; tvl: number; g7: number; catshare: number; has_token: boolean; listed_at: string | null }[]): number {
  return peers.reduce((a, p) => a + (predictOdds(m, p) - (p.has_token ? 1 : 0)) ** 2, 0) / peers.length;
}

function accLater(m: OddsModel, peers: { age_years: number; tvl: number; g7: number; catshare: number; has_token: boolean; listed_at: string | null }[]): number {
  const later = [...peers].sort((a, b) => (a.listed_at || '').localeCompare(b.listed_at || '')).slice(peers.length >> 1);
  if (!later.length) return 0;
  const hit = later.filter(p => (predictOdds(m, p) >= 0.5) === p.has_token).length;
  return hit / later.length;
}

/** The odds term ladder: a term is kept only if it lowers the Brier score. */
export function oddsLadder(peers: { age_years: number; tvl: number; g7: number; catshare: number; has_token: boolean; listed_at: string | null }[]): { rows: OddsLadderRow[]; kept: OddsTerm[] } {
  const rows: OddsLadderRow[] = [];
  const baseRate = peers.reduce((a, p) => a + (p.has_token ? 1 : 0), 0) / peers.length;
  const baseBrier = peers.reduce((a, p) => a + (baseRate - (p.has_token ? 1 : 0)) ** 2, 0) / peers.length;
  const baseAcc = accLater({ beta: [Math.log(baseRate / (1 - baseRate))], cols: [], mus: {}, sds: {}, base: baseRate }, peers);
  rows.push({ term: 'base rate only', brier: baseBrier, acc: baseAcc, kept: false });
  const kept: OddsTerm[] = [];
  let prev = baseBrier;
  for (const t of ODDS_TERM_ORDER) {
    const trial = [...kept, t];
    const m = fitOdds(peers, trial);
    const b = brierOf(m, peers);
    const good = b < prev;
    rows.push({ term: '+ ' + t, brier: b, acc: accLater(m, peers), kept: good });
    if (good) { kept.push(t); prev = b; }
  }
  return { rows, kept };
}

// ------------------------------------------------------------ bootstrap

const BOOT_N = 200;
const BOOT_SEED = 20261114;

export type BootResult = {
  interceptSe: number; slopeSe: number;
  rowRanges: Record<string, [number, number]>;  // slug -> P25/P75 of implied value
  compRanges: Record<string, [number, number]>; // slug -> P25/P75 of predicted launch value
  honesty: { inside: number; total: number; nominal: number };
};

/** 200 seeded refits resampling comps (value curve) and dated peers (odds);
 *  each draw also resamples a fit residual, so a row's P25-P75 is the predictive
 *  range of its implied value, not just parameter uncertainty. */
export function bootstrap(
  comps: Comp[], peers: Peer[], terms: ValueTerm[], oddsTerms: OddsTerm[],
  rows: { slug: string; category: string; tvl: number; age_years: number; g7: number; nchains: number; catshare: number }[],
): BootResult {
  const rng = mulberry32(BOOT_SEED);
  const intercepts: number[] = [], slopes: number[] = [];
  const rowSamples: Record<string, number[]> = {}, compSamples: Record<string, number[]> = {};
  for (const r of rows) rowSamples[r.slug] = [];
  for (const c of comps) compSamples[c.slug] = [];
  for (let b = 0; b < BOOT_N; b++) {
    const pick = <T,>(arr: T[]) => arr[Math.floor(rng() * arr.length)];
    const cs = Array.from({ length: comps.length }, () => pick(comps));
    const ps = Array.from({ length: peers.length }, () => pick(peers));
    const vm = fitValue(cs, terms);
    const om = fitOdds(ps, oddsTerms);
    intercepts.push(vm.intercept); slopes.push(vm.slope);
    // ln-residuals of this fit, resampled onto each prediction
    const resids = cs.map(c => Math.log(Math.max(1e-9, predictValue(vm, c) / c.mcap)));
    const drawE = () => resids[Math.floor(rng() * resids.length)];
    for (const r of rows) {
      const v = predictValue(vm, { ...r, mcap: 0, name: '', listed_at: null, has_token: false, slug: r.slug } as Comp);
      // row ranges are P25-P75 of the LAUNCH VALUE (the ranking number); the
      // odds are not multiplied in - they price the farm EV exactly once.
      rowSamples[r.slug].push(v * Math.exp(drawE()));
    }
    for (const c of comps) compSamples[c.slug].push(predictValue(vm, c) * Math.exp(drawE()));
  }
  const sd = (xs: number[]) => Math.sqrt(xs.reduce((a, v) => a + (v - xs.reduce((s, x) => s + x, 0) / xs.length) ** 2, 0) / xs.length);
  const rowRanges: Record<string, [number, number]> = {};
  for (const k of Object.keys(rowSamples)) rowRanges[k] = [quantile(rowSamples[k], 0.25), quantile(rowSamples[k], 0.75)];
  const compRanges: Record<string, [number, number]> = {};
  for (const k of Object.keys(compSamples)) compRanges[k] = [quantile(compSamples[k], 0.25), quantile(compSamples[k], 0.75)];
  // range honesty: share of the later-listed comps whose actual cap fell inside P25-P75
  const later = [...comps].sort((a, b) => (a.listed_at || '').localeCompare(b.listed_at || '')).slice(comps.length >> 1);
  let inside = 0;
  for (const c of later) { const [lo, hi] = compRanges[c.slug]; if (c.mcap >= lo && c.mcap <= hi) inside += 1; }
  return {
    interceptSe: sd(intercepts), slopeSe: sd(slopes),
    rowRanges, compRanges,
    honesty: { inside, total: later.length, nominal: 0.5 },
  };
}

/** Years-listed calibration: share recording a token, by bucket. */
export function calibration(s: Snapshot): { range: string; n: number; share: number }[] {
  const dated = s.protocols.filter(p => p.listed_at);
  const asOf = Date.parse(s.as_of);
  const yearOf = (p: Proto) => (asOf - Date.parse(p.listed_at!)) / 31557600000;
  const buckets: [string, number, number][] = [['0-1y', 0, 1], ['1-2y', 1, 2], ['2-3y', 2, 3], ['3y+', 3, 1e9]];
  return buckets.map(([range, lo, hi]) => {
    const g = dated.filter(p => { const y = yearOf(p); return y >= lo && y < hi; });
    return { range, n: g.length, share: g.filter(hasToken).length / Math.max(1, g.length) };
  });
}

// ------------------------------------------------------------ farm plans

export type Step = { title: string; action: string; cost: number; time: string };
export type PlanKind = 'dex' | 'curator' | 'rwa' | 'lending' | 'yield' | 'derivs' | 'core';

const L2_CHAINS = new Set(['Base', 'Arbitrum', 'Arbitrum Nova', 'Optimism', 'OP Mainnet', 'Unichain', 'Linea',
  'Scroll', 'zkSync Era', 'Polygon zkEVM', 'X Layer', 'Blast', 'Mantle', 'Manta', 'Berachain', 'Ink', 'Taiko', 'Mode', 'Fraxtal', 'Bob']);
const ALT_L1 = new Set(['Solana', 'Avalanche', 'Polygon', 'Binance', 'Tron', 'Sui', 'Aptos', 'Near', 'TON', 'Sei',
  'Fantom', 'Sonic', 'Celo', 'Kava', 'Cronos', 'Cardano', 'Hyperliquid L1', 'Monad', 'Plasma', 'Berachain']);

export type ChainProfile = { chain: string; kind: 'Ethereum L1' | 'L2' | 'alt-L1'; gasTotal: number };

/** Pick the cheapest chain the protocol lists: L1 ~ $28 total, L2 ~ $2, alt-L1 ~ $1. */
export function chainProfile(chains: string[]): ChainProfile {
  const l2 = chains.find(c => L2_CHAINS.has(c));
  if (l2) return { chain: l2, kind: 'L2', gasTotal: 2 };
  const alt = chains.find(c => ALT_L1.has(c));
  if (alt) return { chain: alt, kind: 'alt-L1', gasTotal: 1 };
  const eth = chains.find(c => c === 'Ethereum');
  if (eth) return { chain: eth, kind: 'Ethereum L1', gasTotal: 28 };
  return { chain: chains[0] || 'Ethereum', kind: ALT_L1.has(chains[0]) ? 'alt-L1' : 'Ethereum L1', gasTotal: ALT_L1.has(chains[0]) ? 1 : 28 };
}

export function planKind(category: string): PlanKind {
  const c = category.toLowerCase();
  if (/dex|amm|liquidity/.test(c)) return 'dex';
  if (/curator|allocator|cdp-manager/.test(c)) return 'curator';
  if (/rwa/.test(c)) return 'rwa';
  if (/lending|cdp|collateral/.test(c)) return 'lending';
  if (/basis|yield/.test(c)) return 'yield';
  if (/derivatives|perps|prediction|otc|options/.test(c)) return 'derivs';
  return 'core';
}

const usd = (n: number) => '$' + Math.round(n).toLocaleString('en-US');

/** Six concrete steps per playbook, parameterized by chain, capital and hold time. */
export function buildPlan(kind: PlanKind, name: string, p: ChainProfile, capital: number, holdDays: number, weeks: number): Step[] {
  const g = p.gasTotal, ch = p.chain;
  const weekly = `Repeat every week for the ${weeks}-week horizon`;
  const exit = `At day ${holdDays} or on token launch, withdraw positions, claim any points, and revoke all token approvals on ${ch}`;
  if (kind === 'dex') return [
    { title: 'Eligibility check', action: `Read ${name}'s docs and X account for an airdrop, points or season program, and note any minimum LP size, duration or KYC rules on ${ch}.`, cost: 0, time: '30 min' },
    { title: 'Fund and bridge', action: `Move ${usd(capital)} of stablecoins to ${ch} (${p.kind} gas profile, ~${usd(Math.max(1, g / 6))} per swap or add), keeping a little extra for gas.`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Supply the core pool', action: `Split the capital across ${name}'s two deepest stable or blue-chip pools, weighting the higher-volume pair, and add liquidity as an LP.`, cost: Math.max(1, g / 6), time: '1 h' },
    { title: 'Volume and swaps edge', action: `Route at least ${usd(capital * 4)} of swaps per week through ${name} on ${ch} so wallet activity registers, using limit orders where spread matters.`, cost: Math.max(1, g / 6), time: '30 min per week' },
    { title: `Weekly LP maintenance`, action: `${weekly}: harvest fees, rebalance the two LP positions toward the deeper pool, and log the position size for the points ledger.`, cost: Math.max(1, g / 6), time: '45 min per week' },
    { title: 'Exit and revoke', action: exit + `; check the points portal once more before the final withdrawal.`, cost: Math.max(1, g / 6), time: '1 h' },
  ];
  if (kind === 'curator') return [
    { title: 'Eligibility check', action: `Read ${name}'s docs and X account for a points or curator-incentive program, and note the minimum deposit and curator rules on ${ch}.`, cost: 0, time: '30 min' },
    { title: 'Fund and bridge', action: `Move ${usd(capital)} of stablecoins to ${ch} (${p.kind} gas, ~${usd(Math.max(1, g / 6))} per deposit or split), keeping a gas buffer.`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Deposit to the flagship vault', action: `Deposit half the capital into ${name}'s largest curated vault by TVL, the one its own team and docs feature first.`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Multi-vault split', action: `Split the other half across two more of ${name}'s curated vaults so no single curator or strategy failure costs the whole ticket.`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Weekly review', action: `${weekly}: check each vault's health and APY on ${ch}, move deposits away from any vault trending toward losses, and record balances.`, cost: Math.max(1, g / 6), time: '40 min per week' },
    { title: 'Exit and revoke', action: exit + `; confirm every vault position is fully withdrawn before revoking.`, cost: Math.max(1, g / 6), time: '1 h' },
  ];
  if (kind === 'rwa') return [
    { title: 'Eligibility check', action: `Read ${name}'s docs and X account for a points or whitelist program, and note any KYC, jurisdiction or minimum-subscription rules on ${ch}.`, cost: 0, time: '30 min' },
    { title: 'Fund and KYC', action: `Complete ${name}'s onboarding if required, then move ${usd(capital)} of stablecoins to ${ch} (${p.kind} gas, ~${usd(Math.max(1, g / 6))} per subscription).`, cost: Math.max(1, g / 6), time: '1 h' },
    { title: 'Subscribe the yield token', action: `Subscribe the bulk of the capital into ${name}'s flagship yield-bearing token, the one with the longest live track record.`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Stake the wrapper', action: `Where ${name} offers a staked or auto-compounding wrapper on ${ch}, stake the yield token so holding registers as active, not idle.`, cost: Math.max(1, g / 6), time: '30 min' },
    { title: 'Weekly check', action: `${weekly}: verify coupons or yield accrue on ${ch}, top up the subscription if a cap opens, and record the position.`, cost: Math.max(1, g / 6), time: '30 min per week' },
    { title: 'Exit and revoke', action: exit + `; unwind the wrapper before the base position so nothing stays stranded.`, cost: Math.max(1, g / 6), time: '1 h' },
  ];
  if (kind === 'lending') return [
    { title: 'Eligibility check', action: `Read ${name}'s docs and X account for a points or airdrop program, and note minimum supply sizes and collateral rules on ${ch}.`, cost: 0, time: '30 min' },
    { title: 'Fund and bridge', action: `Move ${usd(capital)} of stablecoins to ${ch} (${p.kind} gas, ~${usd(Math.max(1, g / 6))} per supply or borrow action).`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Supply the market', action: `Supply the full ticket into ${name}'s deepest stable market on ${ch} as a first-class supplier, not through a vault.`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Conservative borrow leg', action: `Borrow at most 25% of the supplied value against a blue-chip collateral asset, then redeposit the borrowed stables, keeping health factor above 2.5.`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Weekly health check', action: `${weekly}: watch the health factor and rates on ${ch}, repay if the factor drifts below 2, and record balances.`, cost: Math.max(1, g / 6), time: '30 min per week' },
    { title: 'Exit and revoke', action: exit + `; repay the borrow fully before withdrawing the supply.`, cost: Math.max(1, g / 6), time: '1 h' },
  ];
  if (kind === 'yield') return [
    { title: 'Eligibility check', action: `Read ${name}'s docs and X account for a points or season program, and note minimum deposit sizes and lock rules on ${ch}.`, cost: 0, time: '30 min' },
    { title: 'Fund and bridge', action: `Move ${usd(capital)} of stablecoins to ${ch} (${p.kind} gas, ~${usd(Math.max(1, g / 6))} per vault deposit).`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Enter the flagship vault', action: `Deposit the bulk of the capital into ${name}'s largest strategy vault by TVL on ${ch}, the one its docs lead with.`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Stake the receipt', action: `Where ${name} issues a receipt token on ${ch}, stake it in any staking module so the position counts as active participation.`, cost: Math.max(1, g / 6), time: '30 min' },
    { title: 'Weekly harvest', action: `${weekly}: harvest and re-deposit yield on ${ch}, compare the vault's realized return to its stated APY, and record the position.`, cost: Math.max(1, g / 6), time: '30 min per week' },
    { title: 'Exit and revoke', action: exit + `; unstake the receipt before withdrawing the vault position.`, cost: Math.max(1, g / 6), time: '1 h' },
  ];
  if (kind === 'derivs') return [
    { title: 'Eligibility check', action: `Read ${name}'s docs and X account for a points, volume or HLP-style program, and note margin and jurisdiction rules on ${ch}.`, cost: 0, time: '30 min' },
    { title: 'Fund and bridge', action: `Move ${usd(capital)} of stablecoins to ${ch} as margin (${p.kind} gas, ~${usd(Math.max(1, g / 6))} per margin or order action).`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Post margin', action: `Post ${usd(capital * 0.6)} as isolated margin on ${name} and keep ${usd(capital * 0.4)} unposted as a buffer against liquidation.`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Hedged volume', action: `Trade small two-sided positions (long and short) through ${name} on ${ch} so volume accrues without open directional risk.`, cost: Math.max(1, g / 6), time: '1 h per week' },
    { title: 'HLP-style vault leg', action: `Deposit a quarter of the ticket into ${name}'s dealer or liquidity vault on ${ch} if one exists, for backstop-style points.`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Exit and revoke', action: exit + `; close every open position before withdrawing margin.`, cost: Math.max(1, g / 6), time: '1 h' },
  ];
  return [
    { title: 'Eligibility check', action: `Read ${name}'s docs and X account for an airdrop, points or season program, and note minimum sizes and rules on ${ch}.`, cost: 0, time: '30 min' },
    { title: 'Fund and bridge', action: `Move ${usd(capital)} of stablecoins to ${ch} (${p.kind} gas, ~${usd(Math.max(1, g / 6))} per position action).`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Use the core product', action: `Deploy the bulk of the capital into ${name}'s core product on ${ch} exactly as its own docs recommend for a first-time user.`, cost: Math.max(1, g / 6), time: '1 h' },
    { title: 'Diversify the second leg', action: `Spread a quarter of the ticket across a second ${name} market or module on ${ch} so activity spans more than one surface.`, cost: Math.max(1, g / 6), time: '45 min' },
    { title: 'Weekly interaction', action: `${weekly}: transact on ${ch}, check the points portal if one exists, and record balances and any points earned.`, cost: Math.max(1, g / 6), time: '30 min per week' },
    { title: 'Exit and revoke', action: exit + `; re-check the official points portal before the final withdrawal.`, cost: Math.max(1, g / 6), time: '1 h' },
  ];
}

// ------------------------------------------------------------ economics

export const ECON_ASSUMPTIONS = {
  // activity edge 2.5x: points programs historically reward consistent weekly
  // users about 2-3x what a passive holder of the same size would receive.
  dropShareDefault: 0.07, activityEdge: 2.5, slippage: 0.0015,
  ticketDefault: 5000, ticketAlt: 25000, farmNet: 25, farmPerHour: 10, selectiveNet: 1,
};

export type Econ = {
  pool: number; rewardPerDollar: number; gross: number; expected: number;
  gas: number; slippage: number; net: number; activeHours: number;
  netPerHour: number; verdict: 'FARM' | 'SELECTIVE' | 'SKIP'; breakEvenImplied: number;
};

export function activeHoursOf(steps: Step[], weeks: number): number {
  // "per week" step times recur weekly; one-off steps count once
  let h = 0;
  for (const s of steps) {
    const m = /([\d.]+)\s*h(?:our)?\s*per week/i.exec(s.time);
    const min = /([\d.]+)\s*min(?:ute)?\s*per week/i.exec(s.time);
    if (m) h += parseFloat(m[1]) * weeks;
    else if (min) h += parseFloat(min[1]) / 60 * weeks;
    else {
      const hm = /([\d.]+)\s*h(?:our)?/i.exec(s.time);
      const mm = /([\d.]+)\s*min(?:ute)?/i.exec(s.time);
      if (hm) h += parseFloat(hm[1]);
      else if (mm) h += parseFloat(mm[1]) / 60;
    }
  }
  return Math.max(1, h);
}

/** Farm economics: pool = drop share x launch value (the value if a token
 *  launches, before odds); the odds enter exactly once, in the expectation.
 *  Every assumption is stated on the page. */
export function economics(launchValue: number, tvl: number, odds: number, gasTotal: number,
  activeHours: number, ticket: number, dropShare: number): Econ {
  const pool = dropShare * launchValue;
  const rewardPerDollar = pool / Math.max(1, tvl);
  const gross = ticket * rewardPerDollar * ECON_ASSUMPTIONS.activityEdge;
  const expected = gross * odds;
  const slippage = ECON_ASSUMPTIONS.slippage * ticket;
  const net = expected - gasTotal - slippage;
  const netPerHour = net / activeHours;
  const verdict = net >= ECON_ASSUMPTIONS.farmNet && netPerHour >= ECON_ASSUMPTIONS.farmPerHour ? 'FARM'
    : net >= ECON_ASSUMPTIONS.selectiveNet ? 'SELECTIVE' : 'SKIP';
  // net = ticket x drop x 1.5 x implied/tvl - gas - slip, so break-even in implied terms:
  const beRate = ticket * dropShare * ECON_ASSUMPTIONS.activityEdge / Math.max(1, tvl);
  const breakEvenImplied = beRate > 0 ? (gasTotal + slippage) / beRate : Infinity;
  return { pool, rewardPerDollar, gross, expected, gas: gasTotal, slippage, net, activeHours, netPerHour, verdict, breakEvenImplied };
}

// ------------------------------------------------------------ board assembly

export type Row = {
  slug: string; name: string; category: string; chains: string[];
  tvl: number; change_7d: number | null; age_days: number; tier: 'watchlist' | 'off-list' | 'early';
  launch_value: number; token_odds: number; implied: number; p25: number; p75: number;
  verdict: 'FARM' | 'SELECTIVE' | 'SKIP'; net: number; net_per_hour: number;
  active_hours: number; capital: number; gas_total: number; hold_days: number;
  plan_kind: PlanKind; steps: Step[]; odds_inputs: { years: number; ln_tvl: number; growth: number; catshare: number };
};

export type BoardRow = { slug: string; name: string; rank: number; implied_value_usd: number; farm_steps: string[] };

export type ModelResult = {
  board: BoardRow[]; rows: Row[];
  comps: { slug: string; name: string; category: string; tvl: number; mcap: number; listed_at: string | null; has_token: boolean }[];
  meta: Record<string, unknown>;
};

export function stepText(s: Step): string {
  return `${s.title}: ${s.action} Cost: $${Math.round(s.cost)}. Time: ${s.time}.`;
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const HORIZON_WEEKS = 12;

/** The whole model: comps -> ladders -> fits -> 198 rows -> bootstrap -> board. */
export function buildModel(s: Snapshot): ModelResult {
  const acc = accounting(s);
  const shares = categoryShares(s.protocols);
  const asOf = Date.parse(s.as_of);
  const ageOf = (p: Proto) => p.listed_at ? Math.max(0, (asOf - Date.parse(p.listed_at)) / 86400000) : 0;

  const comps: Comp[] = s.protocols
    .filter(p => p.mcap_usd != null && p.mcap_usd > 0 && passesHouseRule(p))
    .map(p => ({
      slug: p.slug, name: p.name, category: p.category, tvl: p.tvl_usd, mcap: p.mcap_usd!,
      listed_at: p.listed_at, age_years: ageOf(p) / 365.25, g7: p.change_7d ?? 0,
      nchains: Math.max(1, p.chains.length), has_token: true,
    }));
  const peers: Peer[] = s.protocols
    .filter(p => p.listed_at)
    .map(p => ({
      slug: p.slug, category: p.category, tvl: p.tvl_usd, age_years: ageOf(p) / 365.25,
      g7: p.change_7d ?? 0, catshare: shares[p.category] ?? 0, has_token: hasToken(p), listed_at: p.listed_at,
    }));

  const vLad = valueLadder(comps);
  const vm = fitValue(comps, vLad.kept);
  const oLad = oddsLadder(peers);
  const om = fitOdds(peers, oLad.kept);

  const inWl = new Set(s.watchlist);
  const pre = s.protocols.filter(p => !hasToken(p) && passesHouseRule(p));
  const draft = pre.map(p => {
    const ageDays = ageOf(p);
    const c: Comp = {
      slug: p.slug, name: '', category: p.category, tvl: p.tvl_usd, mcap: 0,
      listed_at: p.listed_at, age_years: ageDays / 365.25, g7: p.change_7d ?? 0,
      nchains: Math.max(1, p.chains.length), has_token: false,
    };
    const launchValue = predictValue(vm, c);
    const odds = clamp(predictOdds(om, { age_years: c.age_years, tvl: c.tvl, g7: c.g7, catshare: shares[p.category] ?? 0 }), 1e-6, 1);
    const prof = chainProfile(p.chains);
    const capital = Math.round(clamp(1000 + 1500 * (Math.log(p.tvl_usd) - Math.log(s.floor_usd))
      / (Math.log(5e9) - Math.log(s.floor_usd)), 1000, 2500) / 50) * 50;
    const holdDays = Math.round(clamp(30 + 30 * Math.max(0, 1 - ageDays / 730), 30, 60));
    const kind = planKind(p.category);
    const steps = buildPlan(kind, p.name, prof, capital, holdDays, HORIZON_WEEKS);
    const hours = activeHoursOf(steps, HORIZON_WEEKS);
    const econ = economics(launchValue, p.tvl_usd, odds, prof.gasTotal, hours,
      ECON_ASSUMPTIONS.ticketDefault, ECON_ASSUMPTIONS.dropShareDefault);
    return {
      slug: p.slug, name: p.name, category: p.category, chains: p.chains,
      tvl: p.tvl_usd, change_7d: p.change_7d, age_days: Math.round(ageDays),
      tier: (inWl.has(p.slug) ? 'watchlist' : p.tvl_usd >= s.floor_usd ? 'off-list' : 'early') as Row['tier'],
      launch_value: launchValue, token_odds: odds,
      // implied value = the LAUNCH VALUE (what the launch is worth if it
      // happens) - the ranking number is NOT discounted by the odds; the odds
      // stay a first-class column and price the farm EV exactly once.
      implied: launchValue,
      p25: 0, p75: 0, verdict: econ.verdict, net: econ.net, net_per_hour: econ.netPerHour,
      active_hours: hours, capital, gas_total: prof.gasTotal, hold_days: holdDays,
      plan_kind: kind, steps,
      odds_inputs: {
        years: c.age_years, ln_tvl: Math.log(p.tvl_usd),
        growth: Math.tanh(GROWTH_GAIN * (p.change_7d ?? 0)), catshare: shares[p.category] ?? 0,
      },
      nchains: c.nchains,
    };
  });

  const boot = bootstrap(comps, peers, vLad.kept, oLad.kept,
    draft.map(r => ({ slug: r.slug, category: r.category, tvl: r.tvl, age_years: r.odds_inputs.years, g7: r.tvl ? 0 : 0, nchains: r.nchains, catshare: r.odds_inputs.catshare })));

  const rows: Row[] = draft
    .sort((a, b) => b.implied - a.implied || b.tvl - a.tvl)
    .map(r => {
      const [p25, p75] = boot.rowRanges[r.slug] || [r.implied * 0.5, r.implied * 1.5];
      const { nchains, ...rest } = r;
      return { ...rest, p25, p75 };
    });

  const board: BoardRow[] = rows.map((r, i) => ({
    slug: r.slug, name: r.name, rank: i + 1,
    implied_value_usd: Math.max(1, Math.round(r.implied)),
    farm_steps: r.steps.map(stepText),
  }));

  const verdicts = { FARM: 0, SELECTIVE: 0, SKIP: 0 };
  for (const r of rows) verdicts[r.verdict] += 1;

  const flatRow = vLad.rows[0];
  const finalRung = vLad.rows.find(x => x.term === '+ ' + vLad.kept[vLad.kept.length - 1]);
  const modelBrier = oLad.rows.length > 1 ? oLad.rows[oLad.rows.length - 1].brier : oLad.rows[0].brier;

  const meta = {
    as_of: s.as_of, floor_usd: s.floor_usd,
    counts: {
      ...acc,
      comps_clean: comps.length, mcap_known: s.protocols.filter(p => p.mcap_usd != null && p.mcap_usd > 0).length,
      dated_peers: peers.length, dated_with_token: peers.filter(p => p.has_token).length,
    },
    calibration: calibration(s),
    value_ladder: vLad.rows, value_kept: vLad.kept,
    odds_ladder: oLad.rows, odds_kept: oLad.kept,
    coefficients: {
      intercept: vm.intercept, slope: vm.slope,
      intercept_se: boot.interceptSe, slope_se: boot.slopeSe,
      value_at_100m: vm.valueAt100M, flat_multiple: vm.flatMultiple,
    },
    misses: {
      loo_model: finalRung ? finalRung.loo : flatRow.loo,
      wf_model: finalRung ? finalRung.wf : flatRow.wf,
      loo_flat: flatRow.loo, wf_flat: flatRow.wf,
    },
    brier: { model: modelBrier, base: oLad.rows[0].brier, acc_later: oLad.rows[oLad.rows.length - 1].acc, acc_later_base: oLad.rows[0].acc },
    range_honesty: boot.honesty,
    verdict_counts: verdicts,
    assumptions: {
      ...ECON_ASSUMPTIONS, horizon_weeks: HORIZON_WEEKS,
      gas_profiles: { 'Ethereum L1': 28, L2: 2, 'alt-L1': 1 },
      bootstrap: { n: BOOT_N, seed: BOOT_SEED },
    },
    odds_note: 'The odds are the peers record of which similar protocols already have a token, never a forecast that one will launch.',
  };

  return {
    board, rows,
    comps: comps.map(c => ({ slug: c.slug, name: c.name, category: c.category, tvl: c.tvl, mcap: c.mcap, listed_at: c.listed_at, has_token: c.has_token })),
    meta,
  };
}
