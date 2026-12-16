window.el=(tag,text,cls)=>{const node=document.createElement(tag);if(text!==undefined&&text!==null)node.textContent=String(text);if(cls)node.className=cls;return node};
window.api=async function(url,opts={}){
 const res=await fetch(url,{...opts,headers:{"Content-Type":"application/json",...(opts.headers||{})}});
 let data;try{data=await res.json()}catch{throw Error("Réponse inattendue ("+res.status+")")}
 if(!res.ok)throw Error(data.detail?.message||(typeof data.detail==="string"?data.detail:"Erreur HTTP "+res.status));return data;
};
window.pct=v=>v==null||!Number.isFinite(Number(v))?"N/D":(100*Number(v)).toFixed(1).replace(".",",")+" %";
window.num=v=>v==null||!Number.isFinite(Number(v))?"N/D":Number(v).toFixed(3).replace(".",",");
window.addRow=(table,values)=>{const row=el("tr");for(const v of values)row.append(el("td",v));table.append(row)};
window.notice=(node,message="",error=false)=>{if(!node)return;node.textContent=message;node.classList.toggle("error",error)};
window.empty=(target,message)=>target.replaceChildren(el("div",message,"empty"));
window.kpi=(label,value,description,ic="activity",tone="teal")=>{
 const card=el("div",null,"kpi"),top=el("div",null,"kpi-top"),badge=el("span",null,"feature-icon "+tone);
 badge.innerHTML=icon(ic);top.append(el("span",label),badge);
 card.append(top,el("div",value,"kpi-value"),el("small",description));return card;
};
window.campaignOptions=async select=>{
 const previous=select.value;
 const data=await api("/v1/monitoring/campaigns");
 const first=el("option","Dernière campagne terminée");first.value="";select.replaceChildren(first);
 for(const c of data.campaigns||[]){const o=el("option",c.campaign_id+" · "+(c.status||""));o.value=c.campaign_id;select.append(o)}
 if(previous&&!Array.from(select.options).some(o=>o.value===previous)){const o=el("option",previous);o.value=previous;select.append(o)}
 select.value=previous;
};
window.campaignQuery=()=>{const id=document.querySelector("#campaign")?.value;return id?"?campaign_id="+encodeURIComponent(id):""};
window.stateLabel={pending:"En attente",running:"En cours",completed:"Terminée",failed:"Échec"};
window.scenarioLabel={baseline:"Référence",lexical_drift:"Dérive lexicale",intent_drift:"Dérive des intentions",new_product:"Nouveau produit",product_remediation:"Remédiation produit",stale_corpus:"Corpus obsolète",corpus_remediation:"Remédiation corpus",llm_outage:"Panne LLM"};
