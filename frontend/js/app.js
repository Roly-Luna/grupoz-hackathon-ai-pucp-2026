const API={model:"/api/model",agent:"/api/agent"};
const statusNode=document.querySelector("#connection-status");
const statusDot=document.querySelector("#connection-dot");
async function checkHealth(){
  const checks=await Promise.allSettled([
    fetch(`${API.model}/health`,{headers:{accept:"application/json"}}),
    fetch(`${API.agent}/health`,{headers:{accept:"application/json"}})
  ]);
  const online=checks.filter(x=>x.status==="fulfilled"&&x.value.ok).length;
  statusNode.textContent=online===2?"Servicios conectados":online===1?"Un servicio disponible":"Servicios sin conexion";
  statusDot.classList.toggle("online",online===2);
}
document.querySelectorAll("[data-layer]").forEach(button=>{
  button.addEventListener("click",()=>{
    document.querySelectorAll("[data-layer]").forEach(item=>item.classList.toggle("selected",item===button));
    const names={temperature:"Temperatura",humidity:"Humedad relativa",wind:"Viento"};
    document.querySelector("#legend-title").textContent=names[button.dataset.layer];
  });
});
document.querySelector("#location-search").addEventListener("keydown",event=>{
  if(event.key==="Enter"&&event.currentTarget.value.trim()){
    document.querySelector("#selected-location").textContent=event.currentTarget.value.trim();
  }
});
document.querySelector("#assistant-form").addEventListener("submit",async event=>{
  event.preventDefault();
  const question=document.querySelector("#assistant-question").value.trim();
  const output=document.querySelector("#assistant-status");
  if(!question)return;
  output.textContent="Consultando al asistente...";
  try{
    const response=await fetch(`${API.agent}/v1/chat`,{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({thread_id:"andes-intelligence-web",message:question})
    });
    if(!response.ok)throw new Error(`HTTP ${response.status}`);
    const data=await response.json();
    output.textContent=data.response||data.answer||data.message||"Respuesta recibida. Revisa la respuesta de la API.";
  }catch(error){
    output.textContent="No fue posible consultar el asistente. Verifica que agent-api este activo.";
  }
});
checkHealth();
setInterval(checkHealth,30000);