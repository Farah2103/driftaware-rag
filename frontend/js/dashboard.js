const select=document.querySelector("#campaign"),statusNode=document.querySelector("#status");
let reports=[],requestId=0;
function drawTrend(){trendChart(document.querySelector("#trend"),reports,metricDefs[document.querySelector("#metric").value])}
async function loadDashboard(refreshOptions=true){
 const id=++requestId;
 try{
  if(refreshOptions)await campaignOptions(select);
  const data=await api("/v1/monitoring/metrics"+campaignQuery());
  if(id!==requestId)return;
  reports=(data.reports||[]).slice().sort((a,b)=>a.week-b.week);
  notice(statusNode,data.campaign_id?data.campaign_id+" · "+reports.length+" semaine(s)":"Aucune campagne terminée. Lancez une simulation.");
  const cards=document.querySelector("#cards"),rows=document.querySelector("#rows");cards.replaceChildren();rows.replaceChildren();
  if(reports.length){
   const r=reports.at(-1);
   cards.append(kpi("Recall@5",pct(r.health?.recall_at_5),"Semaine "+r.week,"target"),
    kpi("Hors distribution",pct(r.health?.ood_rate),"Prédictions disponibles","activity","violet"),
    kpi("Couverture",pct(r.corpus?.document_coverage),"Corpus officiel","layers","blue"),
    kpi("Latence p95",r.health?.latency_p95_ms==null?"N/D":Math.round(r.health.latency_p95_ms)+" ms","Semaine "+r.week,"clock","amber"));
  }
  for(const r of reports)addRow(rows,["S"+r.week,scenarioLabel[r.scenario]||r.scenario,
   (r.official_corpus_version||"N/D")+" / "+(r.indexed_corpus_version||"N/D"),pct(r.health?.recall_at_5),
   pct(r.health?.ood_rate),pct(r.health?.abstention_rate),pct(r.health?.error_rate),r.alerts?.length??0]);
  drawTrend();barChart(document.querySelector("#recallBars"),reports,r=>r.health?.recall_at_5);
  barChart(document.querySelector("#staleBars"),reports,r=>metricDefs.stale.get(r));
 }catch(e){if(id===requestId)notice(statusNode,e.message,true)}
}
async function experiments(){
 const versions=document.querySelector("#versions"),policies=document.querySelector("#policies");
 try{
  const data=await api("/v1/monitoring/experiments");
  versions.replaceChildren();policies.replaceChildren();
  const v=Object.entries(data.retrieval_test?.versions||{});
  if(!v.length)empty(versions,"Aucun rapport final disponible.");
  else for(const [name,r] of v){const row=el("div",null,"bar-row"),track=el("div",null,"bar-track progress-track"),bar=el("span");
   if(r.health?.recall_at_5!=null)bar.style.width=Math.max(0,Math.min(100,r.health.recall_at_5*100))+"%";
   track.append(bar);row.append(el("span",name),track,el("span",pct(r.health?.recall_at_5),"bar-value"));versions.append(row)}
  const p=Object.entries(data.policy_comparison?.policies||{});
  if(!p.length)empty(policies,"Aucune comparaison disponible.");
  else for(const [name,r] of p){const line=el("div",null,"source-card");line.append(el("strong",name),
    el("p","Recall moyen "+pct(r.mean_weekly_recall_at_5)+" · "+(r.applied??0)+" réindexation(s)"));policies.append(line)}
 }catch(e){empty(versions,e.message);empty(policies,e.message)}
}
select.onchange=()=>loadDashboard(false);
document.querySelector("#refresh").onclick=()=>{loadDashboard();experiments()};
document.querySelector("#metric").onchange=drawTrend;
const linked=new URLSearchParams(location.search).get("campaign_id");
if(linked){const o=el("option",linked);o.value=linked;select.append(o);select.value=linked}
loadDashboard();experiments();
