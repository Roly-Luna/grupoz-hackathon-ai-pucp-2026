"""Forward-only paired residual probe; execute with modal_app.experiment, never on test."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from jadnet.data.preprocessing import chronological_split, evaluation_hour_mask, parse_times


ROOT = Path('/tmp/jadnet-artifacts')
RUN = 'v2skill_k5g_c64_bs16_lr0.0002_ep60_s42_20261126-002219'
OUT = ROOT / 'experiments' / 'wind_history_v1'
OUT.mkdir(exist_ok=True, parents=True)
dev = torch.device('cuda')


def kernel(x, fit, query):
    # Normalize only on the fitting days; equal mean squared scale per block.
    z = (x - x[fit].mean(0)) / x[fit].std(0, unbiased=False).clamp_min(0.1)
    return z[query] @ z[fit].T / z.shape[1]


with np.load('/data/train.npz') as data, np.load(ROOT / 'runs' / RUN / 'predictions.npz') as saved:
    t = parse_times(data['times'])
    idx = saved['val_idx']
    _, vi = chronological_split(t, 14, 24)
    assert np.array_equal(idx, vi[evaluation_hour_mask(t[vi])])
    actual = torch.as_tensor(data['Y'][idx], device=dev).permute(0, 3, 1, 2)
    pred = torch.as_tensor(saved['val'], device=dev)
    assert actual.shape == pred.shape and len(idx) == 104
    ratios = (pred-actual).square().mean((0, 2, 3)).sqrt() / pred.new_tensor([25.36, 2.0652, 2.6776, 2.0876])
    assert abs(float(1-ratios.mean()) - 0.46959700635) < 1e-5
    e = (actual-pred)[:, 2:].flatten(1)
    g = torch.as_tensor(data['X'], device=dev).permute(0, 3, 1, 2)
    g = F.adaptive_avg_pool2d(g, (4, 3)).flatten(1)

stamp = t[idx]; dates = stamp.normalize(); days = dates.unique(); hour = stamp.hour.to_numpy()
now = g[idx]; history = []
for i in idx:
    same = np.flatnonzero((t.normalize() == t[i].normalize()) & (t <= t[i]))
    seq = g[same]; history.append(torch.cat([seq[0]-g[i], seq.mean(0)-g[i]]))
hist = torch.stack(history)
clock = F.one_hot(torch.tensor(hour // 3, dtype=torch.long, device=dev), 8).float()
den = np.array([2.6776, 2.0876]); rows = []
for day in days:
    # At least five fitting days; purge the preceding calendar day.
    fit = np.flatnonzero(dates < day - pd.Timedelta(days=1)); q = np.flatnonzero(dates == day)
    if len(dates[fit].unique()) < 5:
        continue
    def blocks(which):
        phase = clock[which] @ clock[fit].T
        k = kernel(now, fit, which)*(1+phase) + phase
        kh = kernel(hist, fit, which)*(1+phase)
        return k, kh
    k, kh = blocks(fit); v, vh = blocks(q); y = e[fit]; mu = y.mean(0)
    reg = 0.15 * len(fit) * torch.eye(len(fit), device=dev)
    def err(a,b):
        p = mu + b @ torch.linalg.solve(a+reg, y-mu)
        return (e[q]-p).reshape(len(q), 2, -1).square().mean(2).cpu().numpy()
    control, extended = err(k,v), err(k+kh,v+vh)
    raw = e[q].reshape(len(q),2,-1).square().mean(2).cpu().numpy()
    for j,i in enumerate(q):
        rows.append(dict(day=str(day.date()), hour=int(hour[i]), **{name+'_'+c:float(arr[j,h]) for name,arr in [('raw',raw),('current',control),('history',extended)] for h,c in enumerate('UV')}))

df = pd.DataFrame(rows); df.to_csv(OUT/'hourly_mse.csv',index=False)
def metrics(group):
    r = {k:np.sqrt(group[[k+'_U',k+'_V']].mean().to_numpy()) for k in ('raw','current','history')}
    return {**{k+'_rmse':a.tolist() for k,a in r.items()}, 'delta_skill':float(((r['current']-r['history'])/den).sum()/4), 'vs_uncorrected':float(((r['raw']-r['history'])/den).sum()/4)}
m = metrics(df); daily = {k:metrics(v) for k,v in df.groupby('day')}; hourly = {str(k):metrics(v) for k,v in df.groupby('hour')}
wins = sum(v['delta_skill']>0 for v in daily.values())
passed = (len(daily)>=5 and wins>len(daily)/2 and m['delta_skill']>=0.005 and all(a<b for a,b in zip(m['history_rmse'],m['current_rmse'])))
result = dict(run=RUN, device=torch.cuda.get_device_name(), dates=len(daily), hours=len(df), wins=wins, passed=passed, overall=m, by_day=daily, by_hour=hourly, wind_order=['U','V'])
(OUT/'diagnostic.json').write_text(json.dumps(result,indent=2)); print(json.dumps({k:v for k,v in result.items() if k not in ('by_day','by_hour')}))