(async()=>{const target=document.querySelector("#homeMetrics"),status=document.querySelector("#homeStatus");
 try{const data=await api("/v1/monitoring/metrics"),r=(data.reports||[]).at(-1);
 if(!r){empty(target,"Aucune campagne terminée.");notice(status,"Lancez une simulation pour afficher les mesures.");return}
 target.replaceChildren(kpi("Recall@5",pct(r.health?.recall_at_5),"Dernière semaine","target"),
 kpi("Couverture",pct(r.corpus?.document_coverage),"Documents officiels","layers","blue"),
 kpi("Hors distribution",pct(r.health?.ood_rate),"Prédictions disponibles","activity","violet"),
 kpi("Alertes",r.alerts?.length??0,"Dernière semaine","bell","amber"));
 notice(status,"Campagne "+data.campaign_id+" · semaine "+r.week);
 }catch(e){notice(status,e.message,true)}})();
