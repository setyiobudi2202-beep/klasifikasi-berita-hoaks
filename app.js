const MODEL_DIR = "./model/";
let modelData = null;
const $ = (id) => document.getElementById(id);
const fmt = (n, digits=8) => Number(n).toFixed(digits);
const labelName = (v) => Number(v) === 0 ? "Bukan Hoaks" : "Hoaks";

async function loadModel(){
  $("model-status").textContent = "Memuat data model (sekitar 26 MB)…";
  $("model-status").classList.add("loading");
  try{
    const names=["training-values.f32","training-indices.u16","training-indptr.u32","idf.f32","labels.u8","vocabulary.json"];
    const buffers=await Promise.all(names.map(async name=>{
      const response=await fetch(MODEL_DIR+name);
      if(!response.ok) throw new Error("Gagal memuat "+name+" ("+response.status+")");
      return name.endsWith(".json") ? response.json() : response.arrayBuffer();
    }));
    modelData={
      values:new Float32Array(buffers[0]),
      indices:new Uint16Array(buffers[1]),
      indptr:new Uint32Array(buffers[2]),
      idf:new Float32Array(buffers[3]),
      labels:new Uint8Array(buffers[4]),
      vocabulary:buffers[5]
    };
    modelData.featureNames=new Array(modelData.idf.length);
    for(const [word,index] of Object.entries(modelData.vocabulary)) modelData.featureNames[index]=word;
    $("model-status").textContent=`Model siap. ${modelData.labels.length.toLocaleString("id-ID")} data latih berhasil dimuat.`;
    $("model-status").classList.remove("loading");
    $("submit-button").disabled=false;
  }catch(err){
    $("model-status").textContent="Gagal memuat model: "+err.message+". Pastikan semua file di folder model ikut diunggah.";
    $("model-status").classList.add("loading");
  }
}

// Meniru token_pattern sklearn: (?u)\\b\\w\\w+\\b, lowercase, unigram + bigram.
function tokenize(text){
  return text.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [];
}
function makeQuery(text){
  const tokens=tokenize(text), counts=new Map();
  for(let i=0;i<tokens.length;i++){
    const terms=[tokens[i]];
    if(i>0) terms.push(tokens[i-1]+" "+tokens[i]);
    for(const term of terms){
      const idx=modelData.vocabulary[term];
      if(idx!==undefined) counts.set(idx,(counts.get(idx)||0)+1);
    }
  }
  let entries=[];
  for(const [idx,tf] of counts) entries.push([idx,tf*modelData.idf[idx]]);
  let norm=Math.sqrt(entries.reduce((s,x)=>s+x[1]*x[1],0));
  if(norm>0) entries=entries.map(x=>[x[0],x[1]/norm]);
  entries.sort((a,b)=>a[0]-b[0]);
  return entries;
}
function cosineDistance(query,row){
  let a=0,b=0,dot=0;
  while(a<query.length && b<row.end-row.start){
    const qi=query[a][0], ri=modelData.indices[row.start+b];
    if(qi===ri){dot+=query[a][1]*modelData.values[row.start+b];a++;b++;}
    else if(qi<ri)a++; else b++;
  }
  return Math.max(0,Math.min(2,1-dot));
}
function classify(text,k){
  const query=makeQuery(text), n=modelData.labels.length, distances=new Array(n);
  for(let i=0;i<n;i++){
    const start=modelData.indptr[i],end=modelData.indptr[i+1];
    distances[i]={index:i,distance:query.length?cosineDistance(query,{start,end}):1,label:modelData.labels[i]};
  }
  // Tie-breaker by original training-row order.
  distances.sort((a,b)=>a.distance-b.distance||a.index-b.index);
  const neighbors=distances.slice(0,k);
  let weights;
  if(neighbors.some(x=>x.distance===0)) weights=neighbors.map(x=>x.distance===0?1:0);
  else weights=neighbors.map(x=>1/x.distance);
  const votes=[0,0], counts=[0,0];
  neighbors.forEach((item,i)=>{votes[item.label]+=weights[i];counts[item.label]++;});
  const winner=votes[1]>votes[0]?1:0;
  const features=query.map(([idx,weight])=>({word:modelData.featureNames[idx],weight})).sort((a,b)=>b.weight-a.weight).slice(0,30);
  return {distances,neighbors,votes,counts,winner,features};
}
function render(result,k){
  $("results").hidden=false;
  $("prediction").textContent=labelName(result.winner);
  $("prediction-detail").textContent=`Prediksi berdasarkan ${k} tetangga terdekat dengan distance-weighted voting.`;
  $("prediction-label").textContent="Label: "+result.winner;
  $("k-heading").textContent=k;
  $("tfidf-body").innerHTML=result.features.map((x,i)=>`<tr><td>${i+1}</td><td>${escapeHtml(x.word||"")}</td><td>${fmt(x.weight,6)}</td></tr>`).join("")||'<tr><td colspan="3">Tidak ada kata yang cocok dengan kosakata model.</td></tr>';
  $("distance-body").innerHTML=result.distances.map((x,i)=>`<tr><td>${i+1}</td><td>DL-${String(x.index+1).padStart(5,"0")}</td><td>${fmt(x.distance)}</td><td>${labelName(x.label)}</td></tr>`).join("");
  $("neighbors-body").innerHTML=result.neighbors.map((x,i)=>`<tr><td>${i+1}</td><td>DL-${String(x.index+1).padStart(5,"0")}</td><td>${fmt(x.distance)}</td><td>${labelName(x.label)}</td></tr>`).join("");
  $("voting-body").innerHTML=[0,1].map(c=>`<tr><td>${labelName(c)}</td><td>${result.counts[c]}</td><td>${fmt(result.votes[c])}</td></tr>`).join("");
}
function escapeHtml(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
$("classify-form").addEventListener("submit",e=>{
  e.preventDefault();$("error-message").textContent="";
  const text=$("news-text").value.trim(),k=Number($("k-value").value);
  if(!text){$("error-message").textContent="Masukkan teks berita terlebih dahulu.";return;}
  if(!modelData){$("error-message").textContent="Model belum selesai dimuat.";return;}
  $("submit-button").disabled=true;$("submit-button").textContent="Menghitung…";
  setTimeout(()=>{
    try{render(classify(text,k),k);}
    catch(err){$("error-message").textContent="Perhitungan gagal: "+err.message;}
    finally{$("submit-button").disabled=false;$("submit-button").textContent="Proses Klasifikasi";}
  },30);
});
loadModel();
