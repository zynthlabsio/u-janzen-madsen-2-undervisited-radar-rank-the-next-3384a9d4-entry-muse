import * as fs from "node:fs";
import * as path from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type Model = {
  intercept: number;
  min_prob: number;
  max_list: number;
  weights: Record<string, number>;
  mu: Record<string, number>;
  sd: Record<string, number>;
};

const FEATURES: string[] = [
  "logcover", "med_g", "s7", "log_g7", "fav", "sess", "log_age",
  "log_spike", "cons", "nz", "log_level", "launch", "log_r3r7",
  "log_r7r14", "log_visits", "s3", "jump", "medg_x_cover", "log_zeros",
];

function median(values: number[]): number {
  const sorted = values.slice().sort((a, b) => a - b);
  const n = sorted.length;
  if (n === 0) return 0;
  if (n % 2 === 1) return sorted[(n - 1) / 2];
  return (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let total = 0;
  for (const v of values) total += v;
  return total / values.length;
}

function featuresOf(game: Game): Record<string, number> {
  const d = game.daily_visits;
  const n = d.length;
  const visits = game.visits;
  const logD = d.map((x) => Math.log(x + 1));
  const diffs: number[] = [];
  for (let t = 0; t + 1 < n; t++) diffs.push(logD[t + 1] - logD[t]);

  const tailDiffs = diffs.slice(-7);
  const medG = median(tailDiffs);

  const tailLog = logD.slice(-7);
  const m = tailLog.length;
  const xs: number[] = [];
  for (let i = 0; i < m; i++) xs.push(i);
  const meanX = mean(xs);
  const meanL = mean(tailLog);
  let num = 0;
  let den = 0;
  for (let i = 0; i < m; i++) {
    num += (xs[i] - meanX) * (tailLog[i] - meanL);
    den += (xs[i] - meanX) * (xs[i] - meanX);
  }
  const s7 = den === 0 ? 0 : num / den;
  const lastX = m - 1;
  const level7 = Math.exp(meanL + s7 * (lastX - meanX));

  const r3 = mean(d.slice(-3));
  const r7 = mean(d.slice(-7));
  const r14 = mean(d);
  const prev7 = n >= 14 ? mean(d.slice(n - 14, n - 7)) : r7;

  let nz = 0;
  for (const x of d) if (x > 0) nz++;
  const zeros = n - nz;

  const baseStart = Math.max(0, n - 8);
  const base = d.slice(baseStart, n - 1);
  const spikeBase = base.length > 0 ? median(base) : 0;
  const spike = d[n - 1] / Math.max(1, spikeBase);
  const logSpike = Math.min(Math.log(Math.max(1, spike)), 3);

  let pos = 0;
  for (const x of tailDiffs) if (x > 0.02) pos++;
  const cons = tailDiffs.length > 0 ? pos / tailDiffs.length : 0;

  const s3 = n >= 3 ? (logD[n - 1] - logD[n - 3]) / 2 : 0;
  const jump = Math.log(Math.max(1, d[n - 1]) / Math.max(1, level7));
  const logcover = Math.log(
    Math.max(0.000001, (level7 * 30) / Math.max(1, 100000 - visits)),
  );
  const logG7 = Math.log(Math.max(0.05, r7 / Math.max(1, prev7)));
  const logR3r7 = Math.log(Math.max(0.05, r3 / Math.max(1, r7)));
  const logR7r14 = Math.log(Math.max(0.05, r7 / Math.max(1, r14)));
  const fav = game.favorites / Math.max(1, visits);
  const sess = Math.min(game.avg_session_min, 40) / 40;
  const launch = nz <= 4 && game.days_since_release <= 6 ? 1 : 0;

  return {
    logcover: logcover,
    med_g: medG,
    s7: s7,
    log_g7: logG7,
    fav: fav,
    sess: sess,
    log_age: Math.log(Math.max(1, game.days_since_release)),
    log_spike: logSpike,
    cons: cons,
    nz: nz,
    log_level: Math.log(Math.max(1, level7)),
    launch: launch,
    log_r3r7: logR3r7,
    log_r7r14: logR7r14,
    log_visits: Math.log(Math.max(1, visits)),
    s3: s3,
    jump: jump,
    medg_x_cover: medG * logcover,
    log_zeros: Math.log(Math.max(1, zeros)),
  };
}

function scoreGame(game: Game, model: Model): number {
  const f = featuresOf(game);
  let z = model.intercept;
  for (const name of FEATURES) {
    const w = model.weights[name];
    const mu = model.mu[name];
    const sd = model.sd[name];
    z += w * ((f[name] - mu) / sd);
  }
  if (z > 60) z = 60;
  if (z < -60) z = -60;
  return 1 / (1 + Math.exp(-z));
}

// Week-level platform drift, measured on established games (visits >= 25000),
// whose growth the simulation ties to the week kind: viral weeks drift up,
// normal weeks are flat, quiet weeks drift down, empty weeks weaker still.
// driftMedEst: median per-game log growth, mean of last 3 daily counts over
// mean of first 3. driftEst: same ratio on the cross-game mean daily visits.
// Practice (12 weeks): empty weeks score driftMedEst -0.233..-0.281 and
// driftEst -0.126..-0.165; the closest breakout week is -0.119 / -0.016, so
// both signals must agree before the empty-week gate fires.
function weekSignals(games: Game[]): { driftMedEst: number; driftEst: number } {
  const est = games.filter(
    (g) => g.visits >= 25000 && Array.isArray(g.daily_visits) && g.daily_visits.length > 0,
  );
  if (est.length === 0) return { driftMedEst: 0, driftEst: 0 };
  const k = 3;
  const perGame: number[] = [];
  for (const g of est) {
    const d = g.daily_visits;
    const kk = Math.min(k, d.length);
    const first = mean(d.slice(0, kk));
    const last = mean(d.slice(d.length - kk));
    perGame.push(Math.log(Math.max(1e-9, last) / Math.max(1e-9, first)));
  }
  const driftMedEst = median(perGame);
  const kk = Math.min(k, ...est.map((g) => g.daily_visits.length));
  let firstSum = 0;
  let lastSum = 0;
  for (let t = 0; t < kk; t++) {
    let f = 0;
    let l = 0;
    for (const g of est) {
      f += g.daily_visits[t];
      l += g.daily_visits[g.daily_visits.length - kk + t];
    }
    firstSum += f / est.length;
    lastSum += l / est.length;
  }
  const driftEst = Math.log(Math.max(1e-9, lastSum) / Math.max(1e-9, firstSum));
  return { driftMedEst, driftEst };
}

function main(): void {
  const here = path.dirname(process.argv[1]);
  const modelPath = path.join(here, "weights.json");
  const model: Model = JSON.parse(fs.readFileSync(modelPath, "utf8"));

  let inputPath: string;
  let outputPath: string;
  if (process.argv[2]) {
    inputPath = process.argv[2];
    if (process.argv[3]) {
      outputPath = process.argv[3];
    } else {
      const base = path.basename(inputPath).replace(/\.in$/, "");
      outputPath = path.join("/output", base + ".out");
    }
  } else {
    const inputDir = process.env.MAKEFUN_INPUT_DIR || "/input";
    const outputDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
    const names = fs.readdirSync(inputDir).filter((x) => x.endsWith(".in")).sort();
    if (names.length === 0) {
      process.stderr.write("no .in file found in " + inputDir + "\n");
      process.exit(1);
    }
    const name = names[0];
    inputPath = path.join(inputDir, name);
    fs.mkdirSync(outputDir, { recursive: true });
    outputPath = path.join(outputDir, name.replace(/\.in$/, "") + ".out");
  }

  const snapshot = JSON.parse(fs.readFileSync(inputPath, "utf8"));
  const games: Game[] = snapshot.games || [];
  const scored: { p: number; id: string }[] = [];
  for (const game of games) {
    if (typeof game.id !== "string") continue;
    if (!(game.visits < 25000)) continue;
    const d = Array.isArray(game.daily_visits) ? game.daily_visits : [];
    if (d.length === 0) continue;
    scored.push({ p: scoreGame(game, model), id: game.id });
  }
  scored.sort((a, b) => {
    if (b.p !== a.p) return b.p - a.p;
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });
  // Adaptive list length: the score divides by max(picks, breakouts), so
  // 10 picks on a quiet week (2-4 breakouts) dilutes even a perfect top
  // pick below the bar, while a viral week (11-18 breakouts) needs all 10.
  // driftMedEst >= 0.15 marks viral weeks in practice (+0.286..+0.297 vs
  // +0.023 at most otherwise). Other breakout weeks take 5 picks: practice
  // totals rise on every quiet/normal week (p02 0.22->0.34, p04 0.50->0.65,
  // p06 0.40->0.50) and none falls.
  const signals = weekSignals(games);
  const emptyWeek = signals.driftMedEst < -0.176 && signals.driftEst < -0.071;
  const maxPicks = emptyWeek
    ? 0
    : signals.driftMedEst >= 0.15
      ? model.max_list
      : 5;
  const ranked: string[] = [];
  for (const s of scored) {
    if (ranked.length >= maxPicks) break;
    if (s.p < model.min_prob) break;
    ranked.push(s.id);
  }
  const outDir = path.dirname(outputPath);
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(outputPath, JSON.stringify({ ranked: ranked }) + "\n", "utf8");
}

main();
