import {create} from "zustand";
import {persist} from "zustand/middleware";
import type {Message,PredictionResponse} from "./api";
type View="overview"|"forecast"|"assistant";
type State={theme:"light"|"dark";view:View;thread:string;messages:Message[];latest:PredictionResponse|null;setView:(v:View)=>void;toggleTheme:()=>void;addMessage:(m:Message)=>void;setLatest:(p:PredictionResponse)=>void};
const initial=typeof document!=="undefined"&&document.documentElement.classList.contains("dark")?"dark":"light";
export const useStore=create<State>()(persist((set,get)=>({
theme:initial,view:"overview",thread:crypto.randomUUID(),messages:[],latest:null,
setView:view=>set({view}),
toggleTheme:()=>{const theme=get().theme==="dark"?"light":"dark";document.documentElement.classList.toggle("dark",theme==="dark");set({theme})},
addMessage:m=>set(s=>({messages:[...s.messages,m].slice(-40)})),
setLatest:latest=>set({latest})
}),{name:"andes-ui",partialize:s=>({theme:s.theme,thread:s.thread,messages:s.messages,latest:s.latest}) as State,onRehydrateStorage:()=>s=>{if(s)document.documentElement.classList.toggle("dark",s.theme==="dark")}}));