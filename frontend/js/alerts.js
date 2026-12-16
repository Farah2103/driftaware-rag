const alertCampaign=document.querySelector("#campaign"),severity=document.querySelector("#severity"),alertStatus=document.querySelector("#status");
let allAlerts=[];
const alertNames={QUERY_DRIFT:"Dérive des requêtes",SEMANTIC_DRIFT:"Dérive sémantique",KNOWLEDGE_GAP:"Couverture documentaire",
 CORPUS_STALE:"Corpus obsolète",RETRIEVAL_DEGRADED:"Qualité du retrieval",LLM_OUTAGE:"Panne LLM",CONFIGURATION:"Configuration"};
const severityNames={critical:"Critique",warning:"Avertissement",info:"Information"};
function renderAlerts(){
 const stats=document.querySelector("#alertStats"),list=document.querySelector("#alerts"),filter=severity.value;
 stats.replaceChildren(kpi("Total",allAlerts.length,"Alertes de la campagne","bell","blue"),
 ...["critical","warning","info"].map((s,i)=>kpi(severityNames[s],allAlerts.filter(a=>a.severity===s).length,"Gravité",
 ["alert","activity","info"][i],["amber","amber","teal"][i])));
 list.replaceChildren();
 const shown=allAlerts.filter(a=>filter==="all"||a.severity===filter).sort((a,b)=>(a.week||0)-(b.week||0));
 if(!shown.length){empty(list,"Aucune alerte pour cette sélection.");return}
 for(const a of shown){
  const sev=Object.hasOwn(severityNames,a.severity)?a.severity:"info";
  const card=el("article",null,"alert-card "+sev),badge=el("span",null,"feature-icon "+(sev==="critical"?"amber":sev==="warning"?"amber":"blue"));
  badge.innerHTML=icon(sev==="info"?"info":"alert");
  const content=el("div",null,"alert-content"),head=el("div",null,"panel-head");
  head.append(el("h2",alertNames[a.code]||a.code),el("span",severityNames[sev],"pill "+sev));
  content.append(head,el("small",a.week?"Semaine "+a.week:"Campagne"),el("p",a.message||""));
  if(a.metric)content.append(el("p",a.metric+(a.value==null?"":" · "+String(a.value))+(a.threshold==null?"":" · seuil "+String(a.threshold))));
  if(a.recommended_action)content.append(el("p","Action recommandée · "+a.recommended_action));
  card.append(badge,content);list.append(card);
 }
}
async function loadAlerts(refresh=true){
 try{
  if(refresh)await campaignOptions(alertCampaign);
  const d=await api("/v1/monitoring/alerts"+campaignQuery());allAlerts=d.alerts||[];
  notice(alertStatus,d.campaign_id?"Campagne "+d.campaign_id:"Aucune campagne terminée.");renderAlerts();
 }catch(e){notice(alertStatus,e.message,true)}
}
alertCampaign.onchange=()=>loadAlerts(false);severity.onchange=renderAlerts;
document.querySelector("#refresh").onclick=()=>loadAlerts();loadAlerts();
