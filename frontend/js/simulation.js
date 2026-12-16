const simForm=document.querySelector("#simulation"),simStatus=document.querySelector("#status");
const steps=[["baseline","Référence"],["lexical_drift","Dérive lexicale"],["intent_drift","Dérive des intentions"],
 ["new_product","Nouveau produit"],["product_remediation","Remédiation produit"],["stale_corpus","Corpus obsolète"],
 ["corpus_remediation","Remédiation corpus"],["llm_outage","Panne LLM"]];
let active=false;
function timeline(done=0,total=8,state="idle"){
 const box=document.querySelector("#timeline");box.replaceChildren();
 for(let i=0;i<total;i++){
  const row=el("div",null,"step"+(i<done?" done":i===done&&state==="running"?" current":""));
  const dot=el("span",i<done?"":String(i+1),"step-dot");if(i<done)dot.innerHTML=icon("check");
  row.append(dot,el("strong","S"+String(i+1).padStart(2,"0")+" · "+steps[i][1]),
   el("small",i<done?"Terminée":i===done&&state==="running"?"En cours":"En attente"));box.append(row);
 }
}
function updateProgress(r,total){
 const done=Math.min(total,Math.max(0,Number(r.completed_weeks)||0));
 const state=r.status||"pending",percent=Math.round(100*done/total);
 const pill=document.querySelector("#runState");
 pill.textContent=stateLabel[state]||state;pill.className="pill "+(state==="completed"?"success":state==="failed"?"error":state==="running"?"running":"neutral");
 document.querySelector("#progressText").textContent=done+" / "+total+" semaines terminées · "+percent+" %";
 document.querySelector("#progressBar").style.width=percent+"%";
 document.querySelector("#progressTrack").setAttribute("aria-valuenow",percent);
 timeline(done,total,state);
}
async function showResults(cid){
 const data=await api("/v1/monitoring/metrics?campaign_id="+encodeURIComponent(cid));
 const reports=(data.reports||[]).sort((a,b)=>a.week-b.week);
 if(!reports.length)return;
 document.querySelector("#livePanel").hidden=false;
 const target=document.querySelector("#liveResults");target.replaceChildren();
 const cards=el("div",null,"kpi-grid"),r=reports.at(-1);
 cards.append(kpi("Recall@5",pct(r.health?.recall_at_5),"Dernière semaine","target"),
  kpi("Hits obsolètes",pct(r.corpus?.stale_retrieval_rate),"Résultats bruts","layers","blue"),
  kpi("Abstentions",pct(r.health?.abstention_rate),"Réponses","activity","violet"),
  kpi("Alertes",r.alerts?.length??0,"Dernière semaine","bell","amber"));
 const chart=el("div",null,"trend");trendChart(chart,reports,metricDefs.recall);
 target.append(cards,el("h3","Évolution du Recall@5"),chart);
}
async function monitor(cid,total){
 const link=document.querySelector("#openDashboard");link.hidden=false;link.href="/dashboard?campaign_id="+encodeURIComponent(cid);
 let lastDone=-1;
 while(active){
  const r=await api("/v1/simulation/"+encodeURIComponent(cid));
  total=Number(r.total_weeks)||total;updateProgress(r,total);
  notice(simStatus,"Campagne "+cid);
  if((r.completed_weeks||0)>0&&r.completed_weeks!==lastDone){
   try{await showResults(cid);lastDone=r.completed_weeks}catch(e){/* Le rapport peut être en cours d’écriture. */}
  }
  if(["completed","failed"].includes(r.status)){
   if(r.status==="failed")notice(simStatus,"Campagne interrompue · "+(r.error_code||"Consultez les journaux"),true);
   try{sessionStorage.removeItem("driftawareRun")}catch{}
   break;
  }
  await new Promise(resolve=>setTimeout(resolve,1800));
 }
}
simForm.onsubmit=async e=>{
 e.preventDefault();if(active)return;
 const btn=simForm.querySelector("button[type=submit]");btn.disabled=true;active=true;
 document.querySelector("#livePanel").hidden=true;
 const scenario=document.querySelector("#scenario").value;
 const index=steps.findIndex(s=>s[0]===scenario),total=index<0?8:index+1;
 updateProgress({status:"pending",completed_weeks:0},total);notice(simStatus,"Démarrage de la campagne…");
 try{
  const r=await api("/v1/simulation/run",{method:"POST",body:JSON.stringify({
   scenario,n_queries:Number(document.querySelector("#n").value),seed:Number(document.querySelector("#seed").value),
   experimental_replay:document.querySelector("#replay").checked})});
  try{sessionStorage.setItem("driftawareRun",r.campaign_id)}catch{}
  await monitor(r.campaign_id,Number(r.total_weeks)||total);
 }catch(err){notice(simStatus,err.message+" · Vérifiez la connexion avant de relancer.",true)}
 finally{active=false;btn.disabled=false}
};
timeline();
(async()=>{
 let cid;try{cid=sessionStorage.getItem("driftawareRun")}catch{}
 if(!cid)return;
 active=true;const btn=simForm.querySelector("button[type=submit]");btn.disabled=true;
 try{await monitor(cid,8)}catch(e){notice(simStatus,e.message,true)}
 finally{active=false;btn.disabled=false}
})();
