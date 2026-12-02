// Local observer only. Launch with Node; the existing tee owns modal.log.
const fs = require('node:fs');
const path = require('node:path');
const app = 'ap-cCCg1Fara0oUctrXa4uWmr';
const log = path.join(__dirname, 'modal.log');
const journal = path.join(__dirname, 'heartbeats.jsonl');
const root = path.resolve(__dirname, '../..');
const start = Date.now();
let previous = null;

function observe() {
  const h = {timestamp: new Date().toISOString(), app, epoch: null, val_loss: null,
    val_skill: null, validation: 'ausente', state: 'observando'};
  try {
    const raw = fs.readFileSync(log, 'utf8').replace(/\x1b\[[0-9;]*[a-zA-Z]/g, '');
    const text = raw.slice(0, raw.lastIndexOf('\n') + 1); // ignore a partial write
    const ids = [...text.matchAll(/modal\.com\/apps\/[^\s]+\/(ap-[\w-]+)/g)].map(m => m[1]);
    if (!ids.includes(app) || ids.some(id => id !== app)) throw Error('ID Modal ausente o distinto');
    h.run_name = /\| Run (hourprior_[\w.-]+) on cuda/.exec(text)?.[1] ?? null;
    const epochs = [...text.matchAll(/\| epoch\s+(\d+)(?:\/\d+)?\s*\|([^\n]*)/g)];
    const last = epochs.at(-1);
    if (last) {
      h.epoch = Number(last[1]);
      const val = /\| val loss (\S+) skill (\S+)/.exec(last[2]);
      if (val) {
        const [loss, skill] = val.slice(1).map(Number);
        h.validation = [loss, skill].every(Number.isFinite) ? 'finita' : 'no_finita';
        h.val_loss = Number.isFinite(loss) ? loss : null;
        h.val_skill = Number.isFinite(skill) ? skill : null;
      }
      const best = /\(best ([\d.e+-]+) @(\d+)\)/i.exec(last[2]);
      if (best && Number.isFinite(+best[1])) h.best_logged = {skill: +best[1], epoch: +best[2]};
    }
    h.progress = previous === null ? 'primera_lectura' : previous === h.epoch ? 'sin_progreso' : 'avance';
    previous = h.epoch;
    const error = text.split('\n').find(s => /Traceback \(most recent call last\)|\| ERROR \||^.*(?:FloatingPointError|ResourceExhaustedError):|App (?:failed|aborted|stopped by user)/i.test(s));
    if (error || h.validation === 'no_finita') throw Error(error || 'validación no finita');
    if (/Submission downloaded to |App completed\./.test(text)) {
      if (!h.run_name) throw Error('Falta el nombre de corrida');
      h.csv = `submissions/${h.run_name}.csv`;
      h.csv_bytes = fs.statSync(path.join(root, h.csv)).size;
      if (!h.csv_bytes) throw Error('CSV vacío');
      // Use the run-specific JSON emitted by the entrypoint, not a baseline or another run.
      const summary = [...text.matchAll(/\{\s*"run_name"\s*:[\s\S]*?^\}/gm)]
        .map(m => JSON.parse(m[0])).find(s => s.run_name === h.run_name);
      if (!Number.isFinite(summary?.best_val_skill_score) || !Number.isInteger(summary.best_epoch))
        throw Error('No se pudo verificar la mejor métrica en el resumen');
      h.best_final = {epoch: summary.best_epoch, skill: summary.best_val_skill_score};
      h.state = 'finalizada';
    } else if (Date.now() - start >= 4 * 3600_000 + 10 * 60_000) h.state = 'timeout';
  } catch (e) { h.state = 'error'; h.detail = e.message; }
  fs.appendFileSync(journal, JSON.stringify(h) + '\n');
  console.log(JSON.stringify(h));
  if (h.state !== 'observando') {
    clearInterval(timer);
    process.exitCode = h.state === 'finalizada' ? 0 : 1;
  }
}
const timer = setInterval(observe, 60_000);
observe();