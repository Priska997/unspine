// Capture → reproject → clean the margin → search and export → wordmark.
// All geometry is in 1920 × 1080 canvas pixels. Each frame is independent.
const ctx = document.querySelector('canvas').getContext('2d', {alpha:false});
const bg='#101316', slate='#171C21', paper='#F6F2E9', cyan='#43F4E2', amber='#FFB54A';
const muted='#ABB6BE', line='#39424A', mono='Menlo, monospace', serif='Georgia, serif';
const art={};
let data;
window.loadFilm = async d => {
  data=d;
  await Promise.all(d.assets.map(async key=>{
    const img = new Image();
    img.src='/'+key;
    await img.decode();
    art[key]=img;
  }));
};
const clamp = n => Math.min(1,Math.max(0,n));
function ease(t,a,b) {
  const u=clamp((t-a)/(b-a));
  return u*u*(3-2*u);
}
function group(fn,opacity=1,dx=0,dy=0) {
  ctx.save(); ctx.translate(dx,dy); ctx.globalAlpha*=opacity; fn(); ctx.restore();
}
function text(str,x,y,size,color=paper,font=mono,align='left',style='',tracking=0) {
  ctx.font=style+' '+size+'px '+font;
  ctx.letterSpacing=tracking+'px';
  ctx.textAlign=align; ctx.fillStyle=color; ctx.fillText(str,x,y);
  return ctx.measureText(str).width;
}
function title(str,x,y,size,color=paper,italic=false) {
  return text(str,x,y,size,color,serif,'left',italic?'italic':'',-size*.036);
}
function rect(x,y,w,h,color,r=0,border=null) {
  ctx.beginPath(); ctx.roundRect(x,y,w,h,r);
  if (color) {ctx.fillStyle=color;ctx.fill();}
  if (border) {ctx.strokeStyle=border;ctx.lineWidth=2;ctx.stroke();}
}
function clip(x,y,w,h,fn,r=0) {
  group(()=>{rect(x,y,w,h,null,r);ctx.clip();fn();});
}
function stroke(path,color,width=2) {
  ctx.lineWidth=width; ctx.strokeStyle=color;ctx.stroke(new Path2D(path));
}
function dot(x,y,r,color) {
  ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill();
}
function label(str,x,y,color=muted,align='left',size=23) {
  text(str,x,y,size,color,mono,align,'',1.6);
}
function mark(x,y,s,open=1) {
  // Successive leaves flatten out from the spine.
  group(()=>{
    ctx.scale(s,s); ctx.lineCap='round';
    for (const side of [-1,1]) group(()=>{
      ctx.scale(side,1);
      for(let j=0;j<4;j++){
        const h=10+j*9;
        stroke('M 0 '+h+' Q '+(14*open)+' '+(h-10)+' '+(33*open)+' '+(h-10),side===1?cyan:paper,4);
      }
    });
  },1,x,y);
}
function chrome(index,name,detail,t0,t1,t) {
  mark(129,57,1);
  title('Unspine',184,92,49);
  label(name,1460,84,paper,'right');
  for(let k=0;k<4;k++) {
    const x=1500+84*k;
    rect(x,73,72,5,line);
    rect(x,73,72*(k<index?1:k===index?clamp((t-t0)/(t1-t0)):0),5,cyan);
  }
  rect(96,979,1728,2,line);
  text('Synthetic 4K test book · real Unspine output',96,1033,24,muted);
  text(detail,1824,1033,24,muted,mono,'right');
}
function cli(x,y,filename,size,time) {
  const cmd='uv run unspine process '+filename;
  const w=Math.round((cmd.length+2)*size*.602)+98;
  rect(x,y,w,88,slate,12,line);
  text('$',x+32,y+55,size,cyan);
  text(cmd,x+32+size*1.204,y+55,size);
  if (time%1<.65) rect(x+w-49,y+28,15,32,cyan);
}
function capture(t) {
  const {source,count,times}=data;
  chrome(0,'CAPTURE',source.filename+'   /   '+source.width+' × '+source.height,0,3.2,t);
  const turn=Math.floor((t-.27)*30);
  const key=turn<0?'spread0':turn>=24?'spread1':'turn'+turn;
  const x=860,y=148,w=964,h=604;
  clip(x,y,w,h,()=>{
    const push=ease(t,1.09,2.41);
    const height=h*(1+.036*push), width=height*16/9;
    ctx.drawImage(art[key],x+(w-width)/2-16*push,y+(h-height)*.73,width,height);
  },14);
  rect(x,y,w,h,null,14,line);
  const active=turn<13?0:1;
  times.forEach((time,i)=>{
    const left=x+328*i;
    clip(left,778,308,170,()=>{
      ctx.drawImage(art['spread'+i],left,776,308,173.25);
      rect(left,778,308,170,i===active?'#10131608':'#10131659');
      rect(left+10,896,117,42,'#101316ed',5);
      text((time/1000).toFixed(2)+' s',left+68,925,21,i===active?cyan:paper,mono,'center');
    },9);
    rect(left,778,308,170,null,9,i===active?cyan:line);
  });
  label('PHONE VIDEO   /   '+source.duration_ms/1000+' SEC',98,301,cyan);
  title('Film a book.',92,453,122);
  const start=92+title('Get ',92,583,118);
  title('flat pages.',start,583,118,cyan,true);
  text(times.length+' stable spreads   →   '+count+' pages',98,686,34);
  cli(96,766,source.filename,30,t);
}
function corners(x,y,w,h,c,size=26,weight=3) {
  for (const a of [0,1]) for(const b of [0,1]){
    stroke('M '+(x+w*a+size*(1-2*a))+' '+(y+h*b)+' H '+(x+w*a)+' v '+(size*(1-2*b)),c,weight);
  }
}
function divider(x,y,h,opacity) {
  group(()=>{
    rect(x-4,y,8,h,bg);
    rect(x-2,y,4,h,cyan);
    dot(x,y+h*.52,31,bg);
    dot(x,y+h*.52,27,cyan);
    group(()=>stroke('M -6 -8 L -14 0 -6 8 M 6 -8 L 14 0 6 8',bg,3),1,x,y+h*.52);
  },opacity);
}
function flatten(t) {
  const {hero,shadow}=data;
  const metrics=hero.metrics;
  chrome(1,'GEOMETRY','Field Notes on Light   /   p. 04',3.2,8.2,t);
  const grid=ease(t,3.64,4.88), clean=ease(t,5.42,7.1);
  const x=1116,y=130,w=612,h=816;
  rect(x-40,y-14,w+80,h+28,slate,12,line);
  for (let i=1;i<40;i++) for(const a of [0,1]) {
    const length=i%5?8:18;
    rect(x+(a?w+11:-11-length),y+Math.round(i*h/40),length,2,i%5?'#46515B':muted);
  }
  // All three frozen comparison images share the exact same destination.
  const tile = id => ctx.drawImage(art[hero.id+id],x,y,w,h);
  tile('before');
  if(grid>0) clip(x,y,Math.round(w*grid),h,()=>tile('mesh'));
  if(clean>0) clip(x,y,Math.round(w*clean),h,()=>tile('after'));
  if(grid>0 && grid<1) rect(x+Math.round(w*grid)-2,y,4,h,amber);
  const alpha=ease(t,5.39,5.67)*(1-ease(t,6.86,7.12));
  if(alpha) divider(x+Math.round(w*clean),y,h,alpha);
  const state=t<3.64?'CAMERA':clean===1?'FLAT PAGE':clean>0?'FLAT  /  MESH':'UV '+hero.geometry.engine.toUpperCase();
  label('PAGE 04    /    '+state,98,241,cyan);
  title('Straighten lines.',90,381,107);
  title('Keep the color.',89,501,107,cyan,true);
  text('cv2.remap',98,597,33,paper);
  text('·  0 generated pixels',309,597,33,muted);
  rect(96,681,846,2,line);
  const pct=n=>(100*n).toFixed(2)+'%';
  if (metrics.curvature_before!=null && metrics.curvature_after!=null) {
    label('LINE CURVATURE',98,753);
    text(pct(metrics.curvature_before),98,835,48);
    const result=ease(t,3.63,4.16);
    group(()=>text('→ '+pct(metrics.curvature_after),272,835,48),result,-24*(1-result));
  }
  if (shadow!=null) {
    label('SHADOW σ  /  MEDIAN',600,753);
    const result=ease(t,3.8,4.32);
    group(()=>text('−'+(shadow*100).toFixed(1)+'%',600,835,48,cyan),result,0,14*(1-result));
  }
}
function margin(t) {
  chrome(2,'MARGINS','Field Notes on Light   /   p. 02',8.2,11.8,t);
  title('Clear the margin.',92,243,100);
  const u=ease(t,9.32,10.34), focus=ease(t,8.25,8.77);
  const y=354,w=840,h=568;
  for (let i=0;i<2;i++) {
    const x=96+888*i;
    label(i?(u===1?'AFTER':'CLEANUP'):'BEFORE',x,y-28,i?cyan:amber);
    text(i?(u===1?'Margin cleaned':'Removing thumb'):'Thumb on blank paper',x+w,y-28,26,muted,mono,'right');
    clip(x,y,w,h,()=>{
      const width=1440-29*focus;
      const draw=key=>ctx.drawImage(art['p0002'+key],1440-width,696+12*focus,width,h*width/w,x,y,w,h);
      draw('before');
      if(i) clip(x+w-Math.round(w*u),y,Math.round(w*u),h,()=>draw('after'));
    },10);
    const gap=(1-focus)*32;
    if(!i) group(()=>corners(x+718-gap,y+278-gap,101+2*gap,179+2*gap,amber,23,5),focus);
    if(i && u>0 && u<1) divider(x+w-Math.round(w*u),y,h,ease(u,0,.12)*(1-ease(u,.88,1)));
  }
  rect(1044,159,780,108,'#241F19',12,'#604B30');
  stroke('M 1078 231 L 1099 191 1120 231 Z M 1099 204 V 217 M 1099 222 V 225',amber,3);
  text('Over text? Retake the page.',1145,207,31,paper);
  text('[thumb-over-text]',1145,245,25,amber);
}
function exportBook(t) {
  chrome(3,'EXPORT','Agent skill   /   SKILL.md',11.8,14.8,t);
  const x=96,y=352,w=840,h=460;
  title('Search the PDF.',92,238,87);
  title('Edit the Markdown.',980,238,87);
  label('book.pdf   /   04',x,317,cyan);
  label('book.md',984,317,cyan);
  const reveal=ease(t,12.62,13.12);
  const query='visible spectrum';
  rect(550,272,386,62,slate,10,line);
  dot(584,300,13,cyan);
  dot(584,300,10,slate);
  stroke('M 593 309 L 606 322',cyan,4);
  text(query.slice(0,Math.ceil(query.length*ease(t,11.8,12.61))),624,312,28);

  clip(x,y,w,h,()=>{
    // Magnify the real page and map the Vision word boxes to the same viewport.
    const z=.677, ox=x-44*z, oy=y-32*z;
    ctx.drawImage(art.p0004after,ox,oy,1440*z,1920*z);
    const [l,top,r,b]=data.box;
    ctx.globalCompositeOperation='multiply';
    rect(ox+(l-6)*z,oy+(top-2)*z,(r-l+12)*z*reveal,(b-top+5)*z,cyan,3);
  },10);
  rect(984,y,w,h,slate,10,line);
  text('Apple Vision OCR  ·  '+data.words+' words  ·  Offline',x,892,29,muted);
  text('Markdown for Obsidian and LLMs',984,892,30,muted);
  const md=data.markdown.split('\n');
  const sample=[...md.slice(0,7),'',md[8],'',md.find(s=>s==='## Page 4'),md.find(s=>s.startsWith('### 04'))];
  sample.forEach((s,i)=>{
    const x=1024,base=y+42+i*35;
    if (s.includes(':')) {
      const k=s.indexOf(':')+1;
      const width=text(s.slice(0,k),x,base,29,cyan);
      text(s.slice(k),x+width,base,29,paper);
    } else text(s,x,base,29,s.startsWith('#')?paper:muted);
  });
}
function end(t) {
  const open=ease(t,14.8,15.32);
  mark(960,206,2.86,.16+.84*open);
  const size=187;
  ctx.font=size+'px '+serif;
  ctx.letterSpacing='-6px';
  const left=ctx.measureText('UN').width;
  const right=ctx.measureText('SPINE').width;
  const x=(1920-left-right)/2;
  text('UN',x,530,size,paper,serif,'left','',-6);
  text('SPINE',x+left,530,size,cyan,serif,'left','',-6);
  cli(960-397,619,'video.mp4',34,t-14.8);
  text('MIT License  ·  100% local  ·  No generative AI',960,810,29,muted,mono,'center');
}
window.__seek = frame => {
  const t=frame/data.fps;
  ctx.imageSmoothingQuality='high';
  rect(0,0,1920,1080,bg);
  if(t<3.2) capture(t);
  else if(t<8.2) flatten(t);
  else if(t<11.8) margin(t);
  else if(t<14.8) exportBook(t);
  else end(t);
};
