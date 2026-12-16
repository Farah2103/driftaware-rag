const SVGNS="http://www.w3.org/2000/svg";
let chartSerial=0;
function svgNode(tag,attrs={},text){const n=document.createElementNS(SVGNS,tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,String(v));if(text!==undefined)n.textContent=text;return n}
window.metricDefs={
 recall:{label:"Recall@5",get:r=>r.health?.recall_at_5,rate:true},
 stale:{label:"Hits obsolètes",get:r=>r.corpus?.stale_retrieval_rate??r.health?.stale_retrieval_rate,rate:true},
 ood:{label:"Hors distribution",get:r=>r.health?.ood_rate,rate:true},
 abstention:{label:"Abstentions",get:r=>r.health?.abstention_rate,rate:true},
 lexical:{label:"Distance lexicale",get:r=>r.drift?.lexical_distance,rate:false},
 semantic:{label:"Distance sémantique",get:r=>r.drift?.centroid_cosine_distance,rate:false},
 intent:{label:"Distance des intentions",get:r=>r.drift?.intent_js_distance,rate:false},
 errors:{label:"Erreurs",get:r=>r.health?.error_rate,rate:true}
};
window.trendChart=(target,reports,def)=>{
 target.replaceChildren();
 const points=reports.map(r=>({week:r.week,v:def.get(r)}));
 const valid=points.filter(p=>typeof p.v==="number"&&Number.isFinite(p.v));
 if(!valid.length){empty(target,"Aucune mesure disponible pour cet indicateur.");return}
 const W=760,H=248,L=55,R=24,T=18,B=36,iw=W-L-R,ih=H-T-B;
 const max=Math.max(...valid.map(p=>p.v),0);
 const ceiling=def.rate?1:Math.max(0.2,Math.ceil(max*5)/5);
 const x=i=>L+(points.length===1?iw/2:iw*i/(points.length-1));
 const y=v=>T+ih*(1-Math.max(0,Math.min(ceiling,v))/ceiling);
 const svg=svgNode("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":def.label+" par semaine"});
 const fillId="trendFill"+(++chartSerial);
 const defs=svgNode("defs"),gradient=svgNode("linearGradient",{id:fillId,x1:0,y1:0,x2:0,y2:1});
 gradient.append(svgNode("stop",{offset:"0%","stop-color":"#159b8e","stop-opacity":".20"}),svgNode("stop",{offset:"100%","stop-color":"#159b8e","stop-opacity":".015"}));
 defs.append(gradient);svg.append(defs);
 for(let i=0;i<=4;i++){
  const val=ceiling*i/4,yy=y(val);
  svg.append(svgNode("line",{x1:L,y1:yy,x2:W-R,y2:yy,class:"chart-grid"}));
  svg.append(svgNode("text",{x:L-8,y:yy+4,"text-anchor":"end",class:"chart-label"},def.rate?Math.round(val*100)+" %":val.toFixed(2).replace(".",",")));
 }
 points.forEach((p,i)=>svg.append(svgNode("text",{x:x(i),y:H-10,"text-anchor":"middle",class:"chart-label"},"S"+p.week)));
 let segments=[],seg=[];
 points.forEach((p,i)=>{if(typeof p.v==="number"&&Number.isFinite(p.v)){seg.push([x(i),y(p.v)])}else if(seg.length){segments.push(seg);seg=[]}});
 if(seg.length)segments.push(seg);
 for(const s of segments){
  if(s.length>1){const base=T+ih,area=[[s[0][0],base],...s,[s.at(-1)[0],base]];
   svg.append(svgNode("polygon",{points:area.map(p=>p.join(",")).join(" "),fill:"url(#"+fillId+")"}));}
  svg.append(svgNode("polyline",{points:s.map(p=>p.join(",")).join(" "),class:"chart-line"}));
 }
 points.forEach((p,i)=>{if(typeof p.v!=="number"||!Number.isFinite(p.v))return;const dot=svgNode("circle",{cx:x(i),cy:y(p.v),r:5,class:"chart-point"});
 dot.append(svgNode("title",{},"S"+p.week+" · "+(def.rate?pct(p.v):num(p.v))));svg.append(dot)});
 target.append(svg);
};
window.barChart=(target,reports,selector)=>{
 target.replaceChildren();
 if(!reports.length){empty(target,"Aucune semaine disponible.");return}
 for(const r of reports){
  const v=selector(r),row=el("div",null,"bar-row"),track=el("div",null,"bar-track progress-track"),bar=el("span");
  if(typeof v==="number"&&Number.isFinite(v))bar.style.width=Math.max(0,Math.min(100,v*100))+"%";
  track.append(bar);row.append(el("span","S"+r.week),track,el("span",pct(v),"bar-value"));target.append(row);
 }
};
