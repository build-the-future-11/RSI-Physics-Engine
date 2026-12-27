"""Self-contained interactive local report; no external scripts or requests."""

import json
from pathlib import Path


def write_report(data, path):
    payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    Path(path).write_text(TEMPLATE.replace("__DATA__", payload))


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RSI Physics Engine · Simulation report</title>
<style>
:root{color-scheme:dark;font-family:system-ui,sans-serif;background:#101923;color:#e6edf4}
body{max-width:1100px;margin:0 auto;padding:42px 24px}h1{font-size:38px;letter-spacing:-1.5px;margin:8px 0}
.eyebrow{color:#7de2c4;font:12px monospace;letter-spacing:2px}p{color:#a9bbcb;line-height:1.6}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:26px 0}.card{background:#1b2938;padding:20px;border:1px solid #304357;border-radius:12px}
.metric{font:24px monospace;margin-top:10px}label,select{margin-right:12px}select{background:#1b2938;color:inherit;padding:9px;border-radius:6px;border:1px solid #42556a}
svg{width:100%;height:auto;background:#162331;border:1px solid #304357;border-radius:12px;margin:18px 0}
input[type=range]{width:100%}pre{white-space:pre-wrap;font-size:12px;line-height:1.55;max-height:330px;overflow:auto}
.legend{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0}.legend label{cursor:pointer}.small{font-size:12px}
@media(max-width:650px){.grid{grid-template-columns:1fr}h1{font-size:30px}}
</style></head><body>
<div class="eyebrow">RSI / PHYSICS ENGINE</div><h1>Many specialists. One corrected state.</h1>
<p id="parameters"></p><p>Independent closed-loop rollouts, compared with a separate reference solution.</p>
<div class="grid" id="metrics"></div>
<label for="mode">View</label><select id="mode"><option value="position">State component over time</option><option value="velocity">Second component over time</option><option value="phase">First two components</option><option value="error">State error over time</option></select>
<label for="component">Component</label><select id="component"></select>
<div class="legend" id="legend"></div><svg viewBox="0 0 1000 380" role="img" aria-label="Simulation trajectories" id="chart"></svg>
<p class="small" id="axes"></p>
<div class="card"><label for="step">Correction trace · step <span id="stepLabel"></span></label>
<input id="step" type="range" min="0" value="0"><pre id="trace"></pre></div>
<p class="small" id="note"></p>
<script id="data" type="application/json">__DATA__</script><script>
const d=JSON.parse(document.getElementById('data').textContent);
const truthKey=d.trajectories.reference?'reference':'exact';
const colors={[truthKey]:'#edf4fa',euler:'#ffb17a',rk4:'#b29dff',network:'#70e0bd'};
const visible=new Set(Object.keys(colors)), el=id=>document.getElementById(id);
const componentLabels=d.component_labels||['position','velocity'];
componentLabels.forEach((name,index)=>{const option=document.createElement('option');option.value=index;option.textContent=name;el('component').append(option)});
el('parameters').textContent=d.system.kind?`${d.system.kind} · parameters ${d.system.parameters.join(', ')} · Δt ${d.dt} · ${d.steps} steps`:`Unit-mass oscillator · ω ${d.system.omega} · damping ${d.system.damping} · force ${d.system.force} · Δt ${d.dt} · ${d.steps} steps`;
for(const [name,value] of Object.entries(d.rmse)){
 const box=document.createElement('div');box.className='card';
 const title=document.createElement('div');title.textContent=name.toUpperCase()+' / '+(d.metric_label||'rollout RMSE');title.style.color=colors[name];
 const metric=document.createElement('div');metric.className='metric';metric.textContent=value.toExponential(3);box.append(title,metric);el('metrics').append(box);
}
for(const name of Object.keys(colors)){
 const label=document.createElement('label'),check=document.createElement('input');check.type='checkbox';check.checked=true;
 check.addEventListener('change',()=>{check.checked?visible.add(name):visible.delete(name);draw()});
 label.style.color=colors[name];label.append(check,document.createTextNode(' '+name));el('legend').append(label);
}
function draw(){
 const mode=el('mode').value;const series={};
 for(const name of visible){series[name]=d.trajectories[name].map((s,i)=>mode==='phase'?[s[0],s[1]]:[d.time[i],mode==='error'?Math.hypot(...s.map((value,j)=>value-d.trajectories[truthKey][i][j])):s[mode==='velocity'?1:Number(el('component').value)]])}
 const all=Object.values(series).flat();el('chart').replaceChildren();if(!all.length)return;
 let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity;
 for(const [x,y] of all){xmin=Math.min(xmin,x);xmax=Math.max(xmax,x);ymin=Math.min(ymin,y);ymax=Math.max(ymax,y)}
 if(xmax===xmin)xmax=xmin+1;if(ymax===ymin)ymax=ymin+1;
 const ypad=(ymax-ymin)*.08;ymin-=ypad;ymax+=ypad;
 const X=x=>65+(x-xmin)/(xmax-xmin)*910,Y=y=>330-(y-ymin)/(ymax-ymin)*300;
 const add=(tag,attrs,text)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text)n.textContent=text;el('chart').append(n)};
 for(let i=0;i<=4;i++){const y=ymin+(ymax-ymin)*i/4,x=xmin+(xmax-xmin)*i/4;
 add('line',{x1:65,y1:Y(y),x2:975,y2:Y(y),stroke:'#304357'});
 add('text',{x:58,y:Y(y)+4,'text-anchor':'end',fill:'#a9bbcb','font-size':11},y.toPrecision(3));
 add('text',{x:X(x),y:355,'text-anchor':'middle',fill:'#a9bbcb','font-size':11},x.toPrecision(3));}
 for(const[name,points]of Object.entries(series))add('polyline',{points:points.map(([x,y])=>`${X(x)},${Y(y)}`).join(' '),fill:'none',stroke:colors[name],'stroke-width':name==='network'?2.5:1.5,'stroke-dasharray':name===truthKey?'5 4':'none'});
 el('axes').textContent=mode==='phase'?`Horizontal: ${componentLabels[0]} · Vertical: ${componentLabels[1]}`:`Horizontal: time · Vertical: ${mode==='error'?'Euclidean state error (physical units)':componentLabels[mode==='velocity'?1:Number(el('component').value)]}`;
}
function trace(){const i=Number(el('step').value);el('stepLabel').textContent=String(i+1);el('trace').textContent=JSON.stringify(d.trace[i],null,2)}
el('step').max=d.steps-1;el('step').addEventListener('input',trace);el('mode').addEventListener('change',draw);el('component').addEventListener('change',draw);
el('note').textContent=d.note+` Accepted ${d.accepted_steps}/${d.steps} steps. Agents: ${d.agents.join(', ')}.`;draw();trace();
</script></body></html>"""
