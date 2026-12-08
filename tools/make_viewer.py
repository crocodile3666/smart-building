"""Build a self-contained HTML viewer from a recorded trajectory.

Beyond zone temperature -- which was the user's complaint about v1 -- this shows
every channel the controller actually sees:

* zone tiles          temperature vs each zone's own comfort deadband, and the
                      biggest offenders at the current instant
* AHU / plant tiles   supply air temperature, static pressure, airflow,
                      recirculation, run state; supply water temperature and pump
                      differential pressure
* channel chart       any of ~11 time series overlaid on their own normalised
                      scale with live values: outdoor air, occupancy, zone mean /
                      min / max, AHU supply temp, static pressure, total flow,
                      water temperature, pump dP, per-step reward
* zone chart          temperature against the deadband, plus damper / reheat
* heat strip          zones x time with an occupancy ribbon on top

    python tools/record_trajectory.py --slice <name> --policy pid_water
    python tools/make_viewer.py --data logs/traj_full.json --out viz/viewer.html
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>建筑状态可视化 · __TITLE__</title>
<style>
  :root{
    --bg:#0d1117; --panel:#161b22; --panel2:#1c2330; --line:#30363d;
    --fg:#e6edf3; --muted:#8b949e; --cold:#3b82f6; --hot:#ef4444;
    --ok:#22c55e; --warn:#f59e0b; --violet:#a78bfa; --cyan:#22d3ee;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);
       font:13px/1.45 ui-sans-serif,system-ui,"Segoe UI","Microsoft YaHei",sans-serif}
  header{padding:13px 18px 10px;border-bottom:1px solid var(--line);
         display:flex;flex-wrap:wrap;gap:12px;align-items:center}
  h1{font-size:15px;margin:0;font-weight:600}
  .sub{color:var(--muted);font-size:12px}
  .spacer{flex:1}
  button,select{background:var(--panel2);color:var(--fg);border:1px solid var(--line);
    border-radius:6px;padding:5px 10px;font:inherit;cursor:pointer}
  button:hover,select:hover{border-color:#4b5563}
  button.on{background:#1d4ed8;border-color:#1d4ed8}
  .wrap{padding:14px 18px;display:grid;gap:14px;grid-template-columns:1fr 300px;
        align-items:start}
  .panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}
  .panel h2{margin:0 0 10px;font-size:12px;font-weight:600;color:var(--muted);
            letter-spacing:.6px;text-transform:uppercase}
  .full{grid-column:1 / -1}
  /* tiles */
  #tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(70px,1fr));gap:6px;
         align-content:start}
  .tile{border-radius:7px;padding:6px 7px 7px;border:1px solid rgba(255,255,255,.07);
        cursor:pointer;transition:transform .06s ease,box-shadow .1s ease;overflow:hidden}
  .tile:hover{transform:translateY(-1px);box-shadow:0 3px 10px rgba(0,0,0,.5)}
  .tile.sel{outline:2px solid #fff;outline-offset:1px}
  .tile .zid{font-size:10px;opacity:.75}
  .tile .val{font-size:15px;font-weight:600;font-variant-numeric:tabular-nums}
  .tile .val span{font-size:10px;font-weight:400;opacity:.7}
  .gauge{position:relative;height:4px;border-radius:2px;margin-top:5px;
         background:rgba(255,255,255,.16)}
  .gauge .band{position:absolute;top:0;bottom:0;border-radius:2px;background:rgba(34,197,94,.55)}
  .gauge .mk{position:absolute;top:-2px;width:2px;height:8px;background:#fff;border-radius:1px}
  /* units */
  #units{display:grid;grid-template-columns:repeat(auto-fill,minmax(178px,1fr));gap:8px}
  .unit{border:1px solid rgba(255,255,255,.08);border-radius:8px;padding:8px 10px;
        background:#121821}
  .unit .hd{display:flex;align-items:center;gap:6px;font-size:11px;color:var(--muted);
            margin-bottom:6px}
  .dot{width:7px;height:7px;border-radius:50%;background:#4b5563}
  .dot.on{background:var(--ok);box-shadow:0 0 6px var(--ok)}
  .unit .big{font-size:17px;font-weight:600;font-variant-numeric:tabular-nums}
  .unit .big span{font-size:10px;font-weight:400;color:var(--muted)}
  .kv{display:flex;justify-content:space-between;font-size:11px;color:var(--muted);
      font-variant-numeric:tabular-nums;margin-top:2px}
  .kv b{color:var(--fg);font-weight:500}
  /* kpi */
  .kpi{display:flex;justify-content:space-between;gap:8px;padding:5px 0;
       border-bottom:1px dashed rgba(255,255,255,.07)}
  .kpi:last-child{border-bottom:0}
  .kpi .k{color:var(--muted);font-size:12px}
  .kpi .v{font-variant-numeric:tabular-nums;font-weight:600}
  .bar{height:7px;border-radius:4px;background:#0b1220;overflow:hidden;margin-top:8px}
  .bar i{display:block;height:100%;background:var(--ok)}
  #worst5{margin-top:12px;border-top:1px solid var(--line);padding-top:10px}
  #worst5 h3{margin:0 0 7px;font-size:11px;font-weight:600;color:var(--muted);
             letter-spacing:.6px;text-transform:uppercase}
  .w5{display:flex;align-items:center;gap:9px;padding:3px 0;cursor:pointer;font-size:12px}
  .w5:hover{background:rgba(255,255,255,.04)}
  .w5 .chip{width:9px;height:9px;border-radius:2px;flex:none}
  .w5 .nm{flex:1}
  .w5 .dv{font-variant-numeric:tabular-nums;color:var(--muted)}
  /* canvases */
  canvas{display:block;width:100%;border-radius:6px;background:#0b1220}
  #heatWrap{position:relative}
  #heatWrap .ph{position:absolute;top:0;bottom:0;width:1px;background:#fff;
                box-shadow:0 0 5px #fff;pointer-events:none}
  .ctl{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
  input[type=range]{-webkit-appearance:none;appearance:none;height:6px;border-radius:3px;
    background:#0b1220;outline:none;flex:1;min-width:150px}
  input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;
    border-radius:50%;background:#e6edf3;cursor:pointer}
  .chks{display:flex;flex-wrap:wrap;gap:4px 12px;margin-bottom:8px;font-size:11px}
  .chks label{display:flex;align-items:center;gap:5px;cursor:pointer;color:var(--muted)}
  .chks label:hover{color:var(--fg)}
  .chks input{accent-color:#1d4ed8}
  .chks .sw{width:9px;height:9px;border-radius:2px}
  .clock{font-variant-numeric:tabular-nums;font-size:15px;font-weight:600}
  .hint{color:var(--muted);font-size:11px;margin-top:6px}
</style>
</head>
<body>
<header>
  <div><h1>建筑状态可视化</h1><div class="sub" id="subtitle"></div></div>
  <div class="spacer"></div>
  <div class="ctl">
    <select id="policy"></select>
    <button id="play">▶ 播放</button>
    <select id="speed">
      <option value="1">1×</option><option value="4" selected>4×</option>
      <option value="12">12×</option><option value="40">40×</option>
    </select>
    <button id="worst">跳到最差时刻</button>
    <button id="mode">配色：偏离带宽</button>
  </div>
</header>

<div class="wrap">
  <div class="panel">
    <h2>温区温度（蓝=低于加热设定点，红=高于制冷设定点）</h2>
    <div id="tiles"></div>
    <div class="hint">点任意温区查看它的完整曲线</div>
    <div id="worst5"><h3>偏离舒适带最大</h3></div>
  </div>

  <div>
    <div class="panel" style="margin-bottom:14px">
      <h2>时刻</h2>
      <div class="clock" id="clock"></div>
      <div class="sub" id="clockSub" style="margin-bottom:8px"></div>
      <input type="range" id="scrub" min="0" max="0" value="0" style="width:100%">
    </div>
    <div class="panel">
      <h2>当前状态</h2>
      <div class="kpi"><span class="k">在带内温区</span><span class="v" id="kIn"></span></div>
      <div class="bar"><i id="kInBar" style="width:100%"></i></div>
      <div class="kpi" style="margin-top:8px"><span class="k">平均超带</span><span class="v" id="kDev"></span></div>
      <div class="kpi"><span class="k">在室人数</span><span class="v" id="kOcc"></span></div>
      <div class="kpi"><span class="k">室外温度</span><span class="v" id="kOut"></span></div>
      <div class="kpi"><span class="k">本步奖励</span><span class="v" id="kR"></span></div>
      <h2 style="margin-top:14px">累计（到当前步）</h2>
      <div class="kpi"><span class="k">舒适损失</span><span class="v" id="kC"></span></div>
      <div class="kpi"><span class="k">能耗</span><span class="v" id="kE"></span></div>
      <div class="kpi"><span class="k">碳排</span><span class="v" id="kK"></span></div>
    </div>
  </div>

  <div class="panel full">
    <h2>机组状态（送风温度 / 静压 / 风量 / 回风 / 启停 · 供水温度 / 泵压差）</h2>
    <div id="units"></div>
  </div>

  <div class="panel full">
    <h2>多通道时序（各自归一化；右侧为当前值）</h2>
    <div class="chks" id="chks"></div>
    <canvas id="multi" height="210"></canvas>
  </div>

  <div class="panel full">
    <h2>所选温区：温度 vs 舒适带（附风阀 / 再热阀）</h2>
    <canvas id="line" height="215"></canvas>
  </div>

  <div class="panel full">
    <h2>全体温区 × 时间（每行一个温区，颜色=偏离量）</h2>
    <div id="heatWrap"><canvas id="heat" height="270"></canvas><div class="ph" id="ph"></div></div>
    <div class="hint">顶行琥珀色=有人时段（只有这时偏离才扣分）。点击跳时刻，点某行选中该温区。</div>
  </div>
</div>

<script>
const D = __DATA__, M = D.meta, SER = D.series;
const policies = Object.keys(SER);
const T = M.steps, V = M.n_zones, K = M.n_ahus, REF = M.band_ref || 2.0;
const ZID = M.zone_ids, AID = M.ahu_ids;
const state = { policy: policies[0], step: 0, playing: false, speed: 4,
                mode: 'dev', sel: 0, acc: 0, last: 0 };
const $ = id => document.getElementById(id);
const S = () => SER[state.policy];

/* ---------- colour ---------- */
const COLD=[59,130,246], HOT=[239,68,68], WHITE=[226,232,240], DARK=[20,101,52];
const mix=(a,b,t)=>`rgb(${a.map((v,i)=>Math.round(v+(b[i]-v)*t)).join(',')})`;
const K2C = k => k - 273.15;

function devColor(tp,heat,cool){
  // diverge from the in-band colour, not from white: a near-white tile made the
  // white value label invisible exactly when the zone was close to the band edge
  if (tp>cool) return mix(DARK,HOT,Math.min(1,(tp-cool)/REF));
  if (tp<heat) return mix(DARK,COLD,Math.min(1,(heat-tp)/REF));
  return mix(DARK,DARK,0);
}
function absColor(t){
  if (t<=18) return mix(COLD,COLD,0);
  if (t>=30) return mix(HOT,HOT,0);
  return t<24 ? mix(COLD,WHITE,(t-18)/6) : mix(WHITE,HOT,(t-24)/6);
}
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const minOf=a=>a.reduce((x,y)=>Math.min(x,y),1e9);
const maxOf=a=>a.reduce((x,y)=>Math.max(x,y),-1e9);

/* ---------- channels for the multi-series chart ---------- */
const CHANNELS = [
  {id:'oat',   name:'室外气温',   unit:'°C', color:'#60a5fa', on:true,
   get:(s,t)=>K2C(s.outside[t])},
  {id:'occ',   name:'占用人数',   unit:'人', color:'#f59e0b', on:true,
   get:(s,t)=>s.occ[t]},
  {id:'zmean', name:'温区均温',   unit:'°C', color:'#e5e7eb', on:true,
   get:(s,t)=>K2C(mean(s.zone.temp[t]))},
  {id:'zmin',  name:'最冷温区',   unit:'°C', color:'#3b82f6', on:false,
   get:(s,t)=>K2C(minOf(s.zone.temp[t]))},
  {id:'zmax',  name:'最热温区',   unit:'°C', color:'#ef4444', on:false,
   get:(s,t)=>K2C(maxOf(s.zone.temp[t]))},
  {id:'ahuT',  name:'AHU 送风温度(均)', unit:'°C', color:'#22d3ee', on:true,
   get:(s,t)=>K2C(mean(s.ahu.temp[t]))},
  {id:'ahuSP', name:'AHU 静压(均)', unit:'Pa', color:'#a78bfa', on:false,
   get:(s,t)=>mean(s.ahu.sp[t])},
  {id:'ahuF',  name:'AHU 总风量', unit:'m³/s', color:'#34d399', on:false,
   get:(s,t)=>s.ahu.flow[t].reduce((x,y)=>x+y,0)},
  {id:'water', name:'供水温度',   unit:'°C', color:'#fb7185', on:true,
   get:(s,t)=>K2C(s.plant.water[t])},
  {id:'dp',    name:'泵压差',     unit:'Pa', color:'#fbbf24', on:false,
   get:(s,t)=>s.plant.dp[t]},
  {id:'rew',   name:'每步奖励',   unit:'',   color:'#c084fc', on:false,
   get:(s,t)=>s.reward[t]},
];

/* ---------- tiles ---------- */
const tiles=[];
function buildTiles(){
  const host=$('tiles'); host.innerHTML=''; tiles.length=0;
  for(let i=0;i<V;i++){
    const el=document.createElement('div');
    el.className='tile'+(i===state.sel?' sel':'');
    el.innerHTML=`<div class="zid">${ZID[i].replace('VAV_','V')}</div>
      <div class="val">--<span>°C</span></div>
      <div class="gauge"><div class="band"></div><div class="mk"></div></div>`;
    el.onclick=()=>{ state.sel=i; buildTiles(); render(); };
    host.appendChild(el); tiles.push(el);
  }
}

function paintTiles(){
  const s=S(), st=state.step;
  const t=s.zone.temp[st], h=s.zone.heat[st], c=s.zone.cool[st];
  let inBand=0, sumDev=0;
  for(let i=0;i<V;i++){
    const el=tiles[i], tp=t[i], hi=h[i], ci=c[i];
    const out = tp>ci ? tp-ci : (tp<hi ? hi-tp : 0);
    if(out<=0) inBand++; sumDev+=out;
    el.style.background = state.mode==='dev' ? devColor(tp,hi,ci) : absColor(K2C(tp));
    el.querySelector('.val').innerHTML = `${K2C(tp).toFixed(1)}<span>°C</span>`;
    const lo=hi-1.5, h2=ci+1.5, span=Math.max(h2-lo,0.5);
    el.querySelector('.band').style.left=(Math.max(0,(hi-lo)/span)*100)+'%';
    el.querySelector('.band').style.right=(100-Math.max(0,Math.min(1,(h2-ci)/span))*100)+'%';
    el.querySelector('.mk').style.left=(Math.max(0,Math.min(1,(tp-lo)/span))*100)+'%';
  }
  $('kIn').textContent = `${inBand} / ${V}`;
  $('kInBar').style.width = (100*inBand/V).toFixed(1)+'%';
  $('kInBar').style.background = inBand===V ? 'var(--ok)' : (inBand*2>=V?'var(--warn)':'var(--hot)');
  $('kDev').textContent = (sumDev/V).toFixed(2)+' K';

  const rank=[];
  for(let i=0;i<V;i++){
    const tp=t[i], hi=h[i], ci=c[i];
    const sg = tp>ci ? tp-ci : (tp<hi ? -(hi-tp) : 0);
    if(sg!==0) rank.push({i, sg});
  }
  rank.sort((a,b)=>Math.abs(b.sg)-Math.abs(a.sg));
  const host=$('worst5'), h3=host.querySelector('h3');
  host.querySelectorAll('.w5').forEach(n=>n.remove());
  h3.textContent = rank.length
    ? `偏离舒适带最大（${rank.length} 个越界）` : '偏离舒适带最大 —— 全部在带内';
  rank.slice(0,5).forEach(r=>{
    const row=document.createElement('div'); row.className='w5';
    const col = r.sg>0 ? 'var(--hot)' : 'var(--cold)';
    row.innerHTML=`<span class="chip" style="background:${col}"></span>
      <span class="nm">${ZID[r.i]}</span>
      <span class="dv">${r.sg>0?'+':''}${r.sg.toFixed(2)} K</span>`;
    row.onclick=()=>{ state.sel=r.i; buildTiles(); render(); };
    host.appendChild(row);
  });
}

/* ---------- AHU / plant unit tiles ---------- */
function buildUnits(){
  const host=$('units'); host.innerHTML='';
  for(let i=0;i<K;i++){
    const el=document.createElement('div'); el.className='unit';
    el.innerHTML=`<div class="hd"><span class="dot" data-run="${i}"></span>
        <span>${AID[i].replace('ahs_ahu_','AHU ')}</span></div>
      <div class="big" data-t="${i}">--<span> °C</span></div>
      <div class="kv"><span>静压</span><b data-sp="${i}">--</b></div>
      <div class="kv"><span>风量</span><b data-f="${i}">--</b></div>
      <div class="kv"><span>回风</span><b data-rc="${i}">--</b></div>`;
    host.appendChild(el);
  }
  const el=document.createElement('div'); el.className='unit';
  el.innerHTML=`<div class="hd"><span class="dot" id="pRun"></span><span>热水泵 (HWS)</span></div>
    <div class="big" id="pWater">--<span> °C</span></div>
    <div class="kv"><span>压差</span><b id="pDp">--</b></div>
    <div class="kv"><span>供热请求</span><b id="pReq">--</b></div>`;
  host.appendChild(el);
}
function paintUnits(){
  const s=S(), st=state.step;
  for(let i=0;i<K;i++){
    const run = s.ahu.run[st][i] >= 0.5;
    const dq = document.querySelector(`.dot[data-run="${i}"]`);
    if(dq) dq.className = 'dot' + (run?' on':'');
    const tq = document.querySelector(`[data-t="${i}"]`);
    if(tq){
      const c = K2C(s.ahu.temp[st][i]);
      tq.innerHTML = `${c.toFixed(1)}<span> °C</span>`;
      tq.style.color = c<16 ? 'var(--cold)' : (c>22 ? 'var(--hot)' : 'var(--fg)');
    }
    const spq=document.querySelector(`[data-sp="${i}"]`);
    if(spq) spq.textContent = s.ahu.sp[st][i].toFixed(0)+' Pa';
    const fq=document.querySelector(`[data-f="${i}"]`);
    if(fq) fq.textContent = s.ahu.flow[st][i].toFixed(2)+' m³/s';
    const rq=document.querySelector(`[data-rc="${i}"]`);
    if(rq) rq.textContent = (s.ahu.recirc[st][i]*100).toFixed(0)+'%';
  }
  const water = K2C(s.plant.water[st]);
  $('pWater').innerHTML = `${water.toFixed(1)}<span> °C</span>`;
  $('pDp').textContent = s.plant.dp[st].toFixed(0)+' Pa';
  $('pReq').textContent = s.plant.heat_req[st].toFixed(0);
  $('pRun').className = 'dot' + (s.plant.run[st]>=0.5?' on':'');
}

/* ---------- kpi ---------- */
function paintKpi(){
  const s=S(), st=state.step;
  $('kOcc').textContent = (s.occ[st]||0).toFixed(0);
  $('kOut').textContent = K2C(s.outside[st]).toFixed(1)+' °C';
  const r=s.reward[st]||0;
  $('kR').textContent = r.toFixed(5);
  $('kR').style.color = r<0 ? 'var(--hot)' : 'var(--ok)';
  let c=0,e=0,k=0;
  for(let i=0;i<=st;i++){ c+=s.comp[i].c; e+=s.comp[i].e; k+=s.comp[i].k; }
  $('kC').textContent = (0.6*c).toFixed(1);
  $('kE').textContent = (-0.2*e).toFixed(1);
  $('kK').textContent = (-0.2*k).toFixed(1);
  const ts=M.timestamps[st]||'';
  $('clock').textContent = ts ? ts.slice(5,16).replace('T',' ') : '';
  $('clockSub').textContent = `第 ${st+1} / ${T} 步 · 每步 5 分钟`;
  $('scrub').value = st;
}

/* ---------- multi-channel chart ---------- */
function drawMulti(){
  const c=$('multi'), dpr=window.devicePixelRatio||1;
  const W=c.clientWidth, H=210;
  c.width=W*dpr; c.height=H*dpr;
  const ctx=c.getContext('2d'); ctx.scale(dpr,dpr);
  ctx.clearRect(0,0,W,H);
  const padL=10, padR=118, padT=8, padB=16;
  const pw=W-padL-padR, ph=H-padT-padB;
  const s=S();
  const active=CHANNELS.filter(ch=>ch.on);
  if(!active.length){
    ctx.fillStyle='#8b949e'; ctx.font='12px ui-sans-serif'; ctx.textAlign='center';
    ctx.fillText('在上面勾选至少一个通道', W/2, H/2); return;
  }
  const X=t=>padL+pw*t/(T-1);
  let row=0;
  for(const ch of active){
    let lo=1e9, hi=-1e9;
    for(let t=0;t<T;t++){ const v=ch.get(s,t); if(v<lo)lo=v; if(v>hi)hi=v; }
    if(!(hi>lo)) { hi=lo+1; }
    const Y=v=>padT+ph*(1-(v-lo)/(hi-lo));
    ctx.beginPath();
    for(let t=0;t<T;t++) ctx.lineTo(X(t),Y(ch.get(s,t)));
    ctx.strokeStyle=ch.color; ctx.lineWidth=1.2; ctx.globalAlpha=.9; ctx.stroke();
    ctx.globalAlpha=1;
    // live value label on the right
    const v=ch.get(s,state.step);
    const txt = `${ch.name.slice(0,8)} ${v.toFixed(Math.abs(v)>=100?0:2)}${ch.unit}`;
    ctx.fillStyle=ch.color; ctx.font='10.5px ui-sans-serif'; ctx.textAlign='left';
    ctx.fillText(txt, W-padR+6, padT+10+row*13);
    row++;
  }
  // playhead
  const px=X(state.step);
  ctx.strokeStyle='rgba(255,255,255,.85)'; ctx.lineWidth=1;
  ctx.beginPath(); ctx.moveTo(px,padT); ctx.lineTo(px,H-padB); ctx.stroke();
  ctx.fillStyle='#8b949e'; ctx.font='9px ui-sans-serif'; ctx.textAlign='center';
  for(let f=0;f<=4;f++){
    const t=Math.round((T-1)*f/4);
    ctx.fillText((M.timestamps[t]||'').slice(5,10), X(t), H-4);
  }
}

/* ---------- selected zone chart ---------- */
function drawLine(){
  const c=$('line'), dpr=window.devicePixelRatio||1;
  const W=c.clientWidth, H=215;
  c.width=W*dpr; c.height=H*dpr;
  const ctx=c.getContext('2d'); ctx.scale(dpr,dpr);
  ctx.clearRect(0,0,W,H);
  const s=S(), i=state.sel;
  const padL=42, padR=12, padT=10, padB=22;
  const pw=W-padL-padR, ph=H-padT-padB;
  let lo=1e9, hi=-1e9;
  for(let t=0;t<T;t++){
    lo=Math.min(lo,s.zone.temp[t][i],s.zone.heat[t][i],s.zone.cool[t][i]);
    hi=Math.max(hi,s.zone.temp[t][i],s.zone.heat[t][i],s.zone.cool[t][i]);
  }
  lo-=0.6; hi+=0.6;
  const X=t=>padL+pw*t/(T-1), Y=v=>padT+ph*(1-(v-lo)/(hi-lo));
  ctx.fillStyle='rgba(245,158,11,.10)';
  for(let t=0;t<T;t++) if((s.occ[t]||0)>0)
    ctx.fillRect(X(t),padT,Math.max(pw/(T-1),1),ph);
  ctx.beginPath();
  for(let t=0;t<T;t++) ctx.lineTo(X(t),Y(s.zone.cool[t][i]));
  for(let t=T-1;t>=0;t--) ctx.lineTo(X(t),Y(s.zone.heat[t][i]));
  ctx.closePath(); ctx.fillStyle='rgba(34,197,94,.16)'; ctx.fill();
  ctx.strokeStyle='rgba(34,197,94,.55)'; ctx.lineWidth=1;
  ctx.beginPath(); for(let t=0;t<T;t++) ctx.lineTo(X(t),Y(s.zone.heat[t][i])); ctx.stroke();
  ctx.beginPath(); for(let t=0;t<T;t++) ctx.lineTo(X(t),Y(s.zone.cool[t][i])); ctx.stroke();
  // damper (0..1) and reheat (0..1) as thin traces on their own scale
  const Yf=v=>padT+ph*(1-v);
  ctx.strokeStyle='rgba(34,211,238,.55)'; ctx.lineWidth=.9; ctx.beginPath();
  for(let t=0;t<T;t++) ctx.lineTo(X(t),Yf(s.zone.damper[t][i])); ctx.stroke();
  ctx.strokeStyle='rgba(251,113,133,.55)'; ctx.lineWidth=.9; ctx.beginPath();
  for(let t=0;t<T;t++) ctx.lineTo(X(t),Yf(s.zone.reheat[t][i])); ctx.stroke();
  ctx.strokeStyle='#e6edf3'; ctx.lineWidth=1.4; ctx.beginPath();
  for(let t=0;t<T;t++) ctx.lineTo(X(t),Y(s.zone.temp[t][i])); ctx.stroke();
  ctx.fillStyle='#8b949e'; ctx.font='10px ui-sans-serif'; ctx.textAlign='right';
  for(let g=0;g<=4;g++){
    const v=lo+(hi-lo)*g/4, y=Y(v);
    ctx.fillText(K2C(v).toFixed(0)+'°', padL-6, y+3);
    ctx.strokeStyle='rgba(255,255,255,.05)';
    ctx.beginPath(); ctx.moveTo(padL,y); ctx.lineTo(W-padR,y); ctx.stroke();
  }
  const px=X(state.step);
  ctx.strokeStyle='#fff'; ctx.lineWidth=1;
  ctx.beginPath(); ctx.moveTo(px,padT); ctx.lineTo(px,H-padB); ctx.stroke();
  ctx.textAlign='left'; ctx.fillStyle='#8b949e';
  const st=state.step;
  ctx.fillText(`${ZID[i]} · 白=温度  绿带=舒适区间 ${K2C(s.zone.heat[st][i]).toFixed(1)}–`
    +`${K2C(s.zone.cool[st][i]).toFixed(1)}°C · 青=风阀 ${(s.zone.damper[st][i]*100).toFixed(0)}%`
    +` · 粉=再热 ${(s.zone.reheat[st][i]*100).toFixed(0)}% · 橙底=有人`, padL, H-6);
}

/* ---------- heat strip ---------- */
function drawHeat(){
  const c=$('heat'), dpr=window.devicePixelRatio||1;
  const W=c.clientWidth, H=270;
  c.width=W*dpr; c.height=H*dpr;
  const ctx=c.getContext('2d'); ctx.scale(dpr,dpr);
  const s=S(), padL=34, padR=8, padT=3, padB=16, occH=13;
  const pw=W-padL-padR, zoneTop=padT+occH+3, ph=H-zoneTop-padB;
  const cw=pw/T, ch=ph/V;
  let maxOcc=1;
  for(let t=0;t<T;t++) maxOcc=Math.max(maxOcc, s.occ[t]||0);
  ctx.fillStyle='#0b1220'; ctx.fillRect(padL,padT,pw,occH);
  for(let t=0;t<T;t++){
    const o=(s.occ[t]||0)/maxOcc;
    if(o>0){ ctx.fillStyle=`rgba(245,158,11,${0.16+0.84*o})`;
             ctx.fillRect(padL+t*cw,padT,Math.ceil(cw),occH); }
  }
  ctx.fillStyle='#8b949e'; ctx.font='9px ui-sans-serif'; ctx.textAlign='right';
  ctx.fillText('占用', padL-4, padT+occH-3);
  for(let t=0;t<T;t++){
    for(let i=0;i<V;i++){
      const tp=s.zone.temp[t][i], h=s.zone.heat[t][i], cc=s.zone.cool[t][i];
      const sg = tp>cc ? tp-cc : (tp<h ? tp-h : 0);
      ctx.fillStyle = state.mode==='dev'
        ? (sg>0 ? mix([11,18,32],HOT,Math.min(1,sg/REF))
                : (sg<0 ? mix([11,18,32],COLD,Math.min(1,-sg/REF)) : '#0b1220'))
        : absColor(K2C(tp));
      ctx.fillRect(padL+t*cw, zoneTop+i*ch, Math.ceil(cw), Math.ceil(ch));
    }
  }
  ctx.fillStyle='#8b949e'; ctx.font='9px ui-sans-serif'; ctx.textAlign='right';
  for(let i=0;i<V;i+=Math.max(1,Math.round(V/12)))
    ctx.fillText(ZID[i].replace('VAV_','V'), padL-4, zoneTop+i*ch+ch/2+3);
  ctx.strokeStyle='rgba(255,255,255,.85)'; ctx.lineWidth=1;
  ctx.strokeRect(padL, zoneTop+state.sel*ch, pw, Math.max(ch,2));
  ctx.textAlign='center'; ctx.fillStyle='#8b949e';
  for(let f=0;f<=4;f++){
    const t=Math.round((T-1)*f/4);
    ctx.fillText((M.timestamps[t]||'').slice(5,10), padL+t*cw, H-4);
  }
  state._geom={padL, zoneTop, pw, ph, cw, ch};
  movePlayhead();
}
function movePlayhead(){
  const g=state._geom; if(!g) return;
  $('ph').style.left=(g.padL+state.step*g.cw)+'px';
}

/* ---------- render ---------- */
function render(){
  paintTiles(); paintUnits(); paintKpi();
  drawMulti(); drawLine(); movePlayhead();
}
function worstStep(){
  const s=S(); let bi=0, bv=1e9;
  for(let t=0;t<T;t++){ if(s.comp[t].c<bv){ bv=s.comp[t].c; bi=t; } }
  return bi;
}
function tick(ts){
  if(!state.last) state.last=ts;
  const dt=(ts-state.last)/1000; state.last=ts;
  if(state.playing){
    state.acc += dt*state.speed*2;
    const n=Math.floor(state.acc);
    if(n>0){ state.acc-=n; state.step=(state.step+n)%T; render(); }
  }
  requestAnimationFrame(tick);
}

function init(){
  $('subtitle').textContent =
    `${M.slice} · ${V} 温区 · ${K} 台 AHU · ${T} 步 × 5 分钟 · 策略 ${state.policy}`;
  const sel=$('policy');
  policies.forEach(p=>{
    const o=document.createElement('option'); o.value=p;
    o.textContent = p + (p==='pid_water'?'（规则底座）':'');
    sel.appendChild(o);
  });
  sel.onchange=e=>{ state.policy=e.target.value; state.step=0; render(); };

  const ck=$('chks');
  CHANNELS.forEach(ch=>{
    const lab=document.createElement('label');
    lab.innerHTML=`<input type="checkbox" ${ch.on?'checked':''}>
      <span class="sw" style="background:${ch.color}"></span><span>${ch.name}</span>`;
    lab.querySelector('input').onchange=e=>{ ch.on=e.target.checked; drawMulti(); };
    ck.appendChild(lab);
  });

  $('play').onclick=()=>{
    state.playing=!state.playing;
    $('play').textContent = state.playing?'⏸ 暂停':'▶ 播放';
    $('play').classList.toggle('on', state.playing);
  };
  $('speed').onchange=e=>{ state.speed=+e.target.value; };
  $('worst').onclick=()=>{ state.step=worstStep(); render(); };
  $('mode').onclick=()=>{
    state.mode = state.mode==='dev' ? 'abs' : 'dev';
    $('mode').textContent = state.mode==='dev' ? '配色：偏离带宽' : '配色：绝对温度';
    drawHeat(); render();
  };
  $('scrub').max=T-1;
  $('scrub').oninput=e=>{ state.step=+e.target.value; render(); };

  $('heat').onclick=e=>{
    const g=state._geom; if(!g) return;
    const r=$('heat').getBoundingClientRect();
    const x=e.clientX-r.left-g.padL, y=e.clientY-r.top-g.zoneTop;
    state.step=Math.max(0,Math.min(T-1,Math.round(x/g.cw)));
    state.sel=Math.max(0,Math.min(V-1,Math.floor(y/g.ch)));
    buildTiles(); render();
  };
  const seek=e=>{
    const r=e.currentTarget.getBoundingClientRect();
    const padL = e.currentTarget.id==='multi' ? 10 : 42;
    const padR = e.currentTarget.id==='multi' ? 118 : 12;
    const pw=r.width-padL-padR;
    state.step=Math.max(0,Math.min(T-1,Math.round((e.clientX-r.left-padL)/pw*(T-1))));
    render();
  };
  $('line').onclick=seek; $('multi').onclick=seek;

  document.addEventListener('keydown',e=>{
    if(e.code==='Space'){ e.preventDefault(); $('play').click(); }
    if(e.code==='ArrowRight'){ state.step=Math.min(T-1,state.step+1); render(); }
    if(e.code==='ArrowLeft'){ state.step=Math.max(0,state.step-1); render(); }
  });
  window.addEventListener('resize',()=>{ drawMulti(); drawLine(); drawHeat(); });

  buildTiles(); buildUnits(); drawHeat();
  state.step = worstStep();
  render();
  requestAnimationFrame(tick);
}
init();
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "logs" / "traj_full.json"))
    ap.add_argument("--out", default=str(ROOT / "viz" / "viewer.html"))
    a = ap.parse_args()

    data = json.loads(Path(a.data).read_text(encoding="utf-8"))
    title = data["meta"]["slice"]
    html = (TEMPLATE
            .replace("__DATA__", json.dumps(data, separators=(",", ":")))
            .replace("__TITLE__", title))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    m = data["meta"]
    print(f"wrote {out}  ({out.stat().st_size/1024:.0f} KiB)")
    print(f"  {m['slice']} | {m['n_zones']} zones | {m['n_ahus']} AHUs | "
          f"{m['steps']} steps | policies {list(data['series'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
