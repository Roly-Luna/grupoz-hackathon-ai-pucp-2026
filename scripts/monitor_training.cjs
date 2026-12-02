// Mirror the latest completed epoch from a fresh Modal log once per minute.
const fs = require('node:fs');
const [log, journal] = process.argv.slice(2);
function observe() {
  const text = fs.existsSync(log) ? fs.readFileSync(log, 'utf8') : '';
  const last = [...text.matchAll(/\| epoch\s+(\d+) \|[^\n]*?val loss (\S+) skill (\S+)/g)].at(-1);
  const rmse = [...text.replace(/\n/g, '').matchAll(/val RMSE RH (\S+) T (\S+) U (\S+) V (\S+)/g)].at(-1);
  const ratio = rmse ? [25.360, 2.0652, 2.6776, 2.0876].map((d, i) => +(rmse[i + 1] / d).toFixed(4)) : null;
  const done = /App completed\.|Submission downloaded to /.test(text);
  const failed = /Traceback \(most recent call last\)|App (?:failed|aborted)/.test(text);
  fs.appendFileSync(journal, JSON.stringify({utc:new Date().toISOString(), epoch:last ? +last[1] : null,
    val_loss:last ? +last[2] : null, val_skill:last ? +last[3] : null, ratio_RH_T_U_V:ratio, state:failed?'error':done?'done':last?'training':'starting'})+'\n');
  if (done || failed) clearInterval(timer);
}
const timer = setInterval(observe, 60_000);
observe();