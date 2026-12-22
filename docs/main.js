'use strict';
const $ = selector => document.querySelector(selector);
const $$ = selector => [...document.querySelectorAll(selector)];
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
function switcher(id, change) {
  const buttons = $$(id + ' button');
  for (const button of buttons) {
    button.addEventListener('click', () => {
      for (const other of buttons) other.setAttribute('aria-pressed', other === button);
      change(button.dataset.key, button.textContent);
    });
  }
}

const menu = $('#menu');
function toggleMenu(open) {
  $('#sections').classList.toggle('open', open);
  menu.setAttribute('aria-expanded', open);
}
menu.onclick = () => toggleMenu(!$('#sections').classList.contains('open'));
document.addEventListener('click', e => { if (!menu.contains(e.target)) toggleMenu(false); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') toggleMenu(false); });
const links = $$('nav a');
function trackScroll() {
  const max = document.documentElement.scrollHeight - innerHeight;
  const progress = max > 0 ? Math.min(1, Math.max(0, scrollY / max)) : 0;
  $('#progress').style.transform = 'scaleX(' + progress + ')';
  const active = progress > .998 ? links.at(-1) : links.filter(a => $(a.hash).getBoundingClientRect().top < 155).at(-1);
  links.forEach(a => a === active ? a.setAttribute('aria-current','location') : a.removeAttribute('aria-current'));
}
addEventListener('scroll', trackScroll, {passive:true});
addEventListener('resize', trackScroll);
addEventListener('load', trackScroll);

// Two spatial-frequency fields fade toward the central typesetting.
const canvas = $('#field');
const ctx = canvas.getContext('2d');
let frame, previous = -100, inView = false;
function drawField(time) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const density = Math.min(2, devicePixelRatio);
  if (canvas.width !== Math.round(w*density) || canvas.height !== Math.round(h*density)) {
    canvas.width = Math.round(w*density);
    canvas.height = Math.round(h*density);
  }
  ctx.setTransform(density,0,0,density,0,0);
  ctx.clearRect(0,0,w,h);
  const reach = Math.min(w * .41, 840);
  const wave = (x,k,side) => {
    const t=x/reach;
    return 193 + 75*side + 89*Math.sin(t*5.2 + side*2.7 + k*.054 + time*.00024)
      + 4.2*k + 15*Math.cos(t*10 - k*.05 + time*.00019);
  };
  for (const side of [0,1]) {
    ctx.save();
    if (side) {ctx.translate(w,0);ctx.scale(-1,1);}
    const tone = side ? '206,83,60' : '41,107,190';
    const fade = ctx.createLinearGradient(0,0,reach,0);
    fade.addColorStop(0,'rgba('+tone+',.28)');
    fade.addColorStop(.64,'rgba('+tone+',.095)');
    fade.addColorStop(1,'rgba('+tone+',0)');
    ctx.strokeStyle = fade;
    ctx.globalAlpha = w < 780 ? .4 : 1;
    ctx.lineWidth=.85;
    for(let k=-15;k<=15;k++) {
      ctx.beginPath();
      for(let x=0;x<=reach;x+=4) ctx.lineTo(x,wave(x,k,side));
      ctx.stroke();
    }
    for (let n=0;n<34;n++) {
      const t=((n*31+17+side*23)%101)/130;
      const x=t*reach;
      const y=n%3 ? wave(x,(n*17)%30-15,side) : 26+((n*53+side*39)%344);
      ctx.fillStyle='rgba('+tone+','+(.68-t*.72)+')';
      ctx.beginPath();ctx.arc(x,y,n%5?1.8:3,0,Math.PI*2);ctx.fill();
      if(n%9===1) ctx.strokeRect(x-9,y-9,18,18);
    }
    ctx.restore();
  }
}
function animate(t) {
  if (t-previous>40) {drawField(t);previous=t;}
  if (inView && !reduced.matches) frame=requestAnimationFrame(animate);
}
function refreshField() {
  cancelAnimationFrame(frame);
  drawField(0);
  if(inView && !reduced.matches) frame=requestAnimationFrame(animate);
}
new IntersectionObserver(([entry])=>{inView=entry.isIntersecting;refreshField();}).observe(canvas);
reduced.addEventListener('change',refreshField);
addEventListener('resize',refreshField);

// The split compares annotated input modalities, separate from model outputs below.
const slider = $('#reveal');
function reveal() {
  $('.split').style.setProperty('--pos',slider.value+'%');
  slider.setAttribute('aria-valuetext',slider.value+'% visible, '+(100-slider.value)+'% thermal');
  const edge = Math.min(46, 12600 / slider.clientWidth);
  $('.left').hidden = +slider.value < edge;
  $('.right').hidden = +slider.value > 100 - edge;
}
slider.oninput = reveal;
addEventListener('resize',reveal);
reveal();
switcher('#scenes',(id,name)=>{
  $('#rgb').src='assets/'+id+'-visible.png';
  $('#ir').src='assets/'+id+'-infrared.png';
  $('#rgb').alt='Visible · '+name;
  $('#ir').alt='Thermal · '+name;
  slider.value=50;
  reveal();
});
const stageText = {
  overview:'Figure 3 · RECON architecture',
  recover:'Figure 3b · Cross-Modal Spatial-Frequency Enhancement',
  convert:'Figure 3c · Modality-Aware Residual Fusion'
};
switcher('#stages',id=>{
  $('#diagram').dataset.view=id;
  $('#diagramLabel').textContent=stageText[id];
});
let light='day';
const detector=$('#detector');
function comparison() {
  const keys=['rgbgt',detector.value,'ours'];
  const labels=['Visible · Ground truth',detector.selectedOptions[0].textContent,'RECON'];
  $$('.compare .enlarge').forEach((el,i)=>{
    const image=el.querySelector('img');
    image.src='assets/'+light+'-'+keys[i]+'.png';
    image.alt=el.dataset.title=(light==='day'?'Daytime':'Nighttime')+' · '+labels[i];
  });
  $('#sceneNote').textContent=light==='day'
    ?'The visible image shows ground truth. The two thermal images show predictions from the selected detector and RECON.'
    :'Several objects along the far bank are easier to distinguish in the thermal image than in the visible image.';
}
switcher('#light',key=>{light=key;comparison();});
detector.onchange=comparison;
comparison();

const modal=$('#lightbox'), viewport=$('.viewport');
function showImages(title,images) {
  $('#modalHeading').textContent=title;
  viewport.className=images.length===2?'viewport pair':'viewport';
  viewport.replaceChildren(...images.map(({src,alt})=>Object.assign(new Image(),{src,alt})));
  modal.showModal();
  viewport.scrollTo(0,0);
}
$('#expandScene').onclick=()=>showImages('Visible and thermal · '+$('#scenes [aria-pressed=true]').textContent,[$('#rgb'),$('#ir')]);
$$('.enlarge').forEach(el=>el.onclick=()=>showImages(el.dataset.title,[el.querySelector('img')]));
$('#close').onclick=()=>modal.close();
modal.onclick=e=>{
  if (e.target===modal) {
    const r=modal.getBoundingClientRect();
    if (e.clientX<r.left || e.clientX>r.right || e.clientY<r.top || e.clientY>r.bottom) modal.close();
  }
};
function zoom(e) {
  const target=e.target.closest('img') || viewport.firstElementChild;
  const r=target.getBoundingClientRect();
  const x=e.clientX?(e.clientX-r.left)/r.width:.5;
  const y=e.clientY?(e.clientY-r.top)/r.height:.5;
  if(viewport.classList.toggle('full')) {
    viewport.scrollLeft=x*target.clientWidth-viewport.clientWidth/2;
    viewport.scrollTop=target.offsetTop-viewport.firstElementChild.offsetTop+y*target.clientHeight-viewport.clientHeight/2;
  } else viewport.scrollTo(0,0);
}
viewport.onclick=zoom;
viewport.setAttribute('aria-label','Click or press Enter to toggle full resolution');
viewport.onkeydown=e=>{if(e.key==='Enter') zoom(e);};

// Main comparisons from Tables 1–3. Each row uses the same 0–100 scale.
const data={
  tiny:{
    title:'RGBT-Tiny · AP<sup>s</sup>',source:'Table 1 · SAFit evaluation on thermal-frame annotations. APˢ is reported overall and by size bin.',
    rows:[['Overall',45.4,48.2],['Extremely tiny',35,37.2],['Tiny',49.9,54.1],['Small',66.2,66.9],['Medium',57.8,58.1],['Large',90,100]]
  },
  drone:{
    title:'RGBTDronePerson · AP<sub>50</sub>',source:'Table 2 · AP at 0.50 IoU. The tiny group combines the three partitions t₁, t₂ and t₃.',
    rows:[['Overall',55.2,57.4],['Tiny',56.7,58],['Tiny 1',21.6,28.5],['Tiny 2',44.3,49.1],['Tiny 3',62.2,62.4],['Small',32.5,35]]
  },
  flir:{title:'FLIR-aligned · AP',source:'Table 3 · General-scale detection with 640 × 640 inputs.',rows:[['AP',47.7,49.4],['AP₅₀',84.4,86.1]]},
  llvip:{title:'LLVIP · AP',source:'Table 3 · General-scale detection with 640 × 640 inputs.',rows:[['AP',68.6,69.8],['AP₅₀',97.3,97.8],['AP₇₅',79.7,81.5]]}
};
function results(key) {
  const {title,source,rows}=data[key], [,baseline,score]=rows[0];
  $('#metric').innerHTML=title;
  $('#value').textContent=score.toFixed(1);
  $('#gain').textContent='+'+(score-baseline).toFixed(1)+' points over Dual RT-DETR (cat)';
  $('#protocol').textContent=source;
  $('#chart').innerHTML=rows.map(([name,a,b])=>
    '<div class="row"><span>'+name+'</span><div class="track">'+[a,b].map((v,i)=>
      '<b style="width:'+v+'%"><em title="'+(i?'RECON':'Dual RT-DETR (cat)')+'">'+v.toFixed(1)+'</em></b>'
    ).join('')+'</div></div>'
  ).join('');
}
switcher('#datasets',results);
results('tiny');
let resetCopy;
$('#copyBib').onclick=async()=>{
  const text=$('#bib').textContent;
  let ok=false;
  try {await navigator.clipboard.writeText(text);ok=true;}
  catch {
    const range=document.createRange(),selection=getSelection();
    range.selectNodeContents($('#bib'));
    selection.removeAllRanges();selection.addRange(range);
    ok=document.execCommand('copy');
    if(ok) selection.removeAllRanges();
  }
  $('#copyBib span').textContent=ok?'Copied!':'Select and copy';
  clearTimeout(resetCopy);
  resetCopy=setTimeout(()=>$('#copyBib span').textContent='Copy BibTeX',2300);
};
