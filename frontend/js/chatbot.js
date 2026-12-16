const chatForm=document.querySelector("#chat"),chatStatus=document.querySelector("#status"),messages=document.querySelector("#messages");
function bubble(role,text){
 const b=el("div",null,"bubble "+role);b.append(el("strong",role==="user"?"Vous":"NovaTel"),el("p",text));
 messages.append(b);messages.scrollTop=messages.scrollHeight;
}
document.querySelectorAll("[data-query]").forEach(b=>b.onclick=()=>{
 document.querySelector("#query").value=b.dataset.query;document.querySelector("#query").focus();
});
chatForm.onsubmit=async e=>{
 e.preventDefault();const query=document.querySelector("#query"),text=query.value.trim(),btn=chatForm.querySelector("button");
 if(!text)return;btn.disabled=true;bubble("user",text);notice(chatStatus,"Recherche en cours…");
 try{
  const r=await api("/v1/chat",{method:"POST",body:JSON.stringify({query:text,mode:document.querySelector("#mode").value})});
  bubble("assistant",r.answer||"Aucune réponse disponible.");query.value="";
  const meta=document.querySelector("#meta"),list=document.querySelector("#sources"),chips=el("div",null,"meta-list");
  for(const value of [r.generation_mode==="abstention"?"Abstention":r.generation_mode,r.provider||"Sans fournisseur",
    r.indexed_corpus_version?"Index "+r.indexed_corpus_version:null,r.retrieval_score==null?null:"Score "+num(r.retrieval_score),
    r.latency_ms==null?null:Math.round(r.latency_ms)+" ms"].filter(Boolean))chips.append(el("span",value,"pill"));
  meta.replaceChildren(chips);list.replaceChildren();
  if(!r.citations?.length)empty(list,"Aucune citation émise pour cette réponse.");
  else for(const c of r.citations){const card=el("div",null,"source-card");card.append(el("strong",c.document_id+" · v"+c.version));
   if(c.chunk_id)card.append(el("small",c.chunk_id));list.append(card)}
  notice(chatStatus,"");
 }catch(err){notice(chatStatus,err.message,true)}
 finally{btn.disabled=false}
};
