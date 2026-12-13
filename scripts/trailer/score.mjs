// Original miniature score. Soft tine notes, filtered paper noise and short
// wooden taps. Render directly to interleaved stereo PCM with a fixed seed.
export function score(seconds) {
  const rate=48000, mix=new Float32Array(2*Math.round(rate*seconds));
  const {sin,exp,PI}=Math;
  let seed=413;
  function voice(start,length,pan,sample) {
    const at=Math.round(start*rate), angle=(1+pan)*PI/4;
    const l=Math.cos(angle),r=sin(angle);
    for(let j=0;j<length*rate && (at+j)*2<mix.length;j++) {
      const v=sample(j/rate);
      mix[2*(at+j)]+=l*v;
      mix[2*(at+j)+1]+=r*v;
    }
  }
  function note(start,midi,level,decay,pan) {
    const w=2*PI*440*2**((midi-69)/12);
    voice(start,decay*8,pan,t=>{
      const phase=t*w;
      const tone=sin(phase+.53*exp(-t*12)*sin(phase*2.01))+.18*sin(phase*2.003)+.07*sin(phase*3.98);
      return level*(1-exp(-t*260))*exp(-t/decay)*tone;
    });
  }
  for(const [start,root,top] of [
    [0,38,[57,64,66,69]], [1.6,45,[64,69,73]], [3.2,35,[57,62,66,73]],
    [5.4,43,[59,62,69]], [7.1,38,[57,64,66]], [8.2,40,[59,66,67]],
    [10.34,45,[61,64,71]], [11.8,43,[59,62,69]], [13.1,45,[64,71,73]],
    [14.8,38,[57,62,66,76,81]]
  ]) {
    note(start,root,.32,.78,0);
    top.forEach((pitch,j)=>note(start+.045*j,pitch,.142-j*.014,.59,j%2?.26:-.24));
  }
  function paper(at,len,gain,pan) {
    let low=0, high=0;
    voice(at,len,pan,t=>{
      seed=(Math.imul(seed,1664525)+1013904223)>>>0;
      const n=seed/2**31-1;
      low+=.036*(n-low);
      high+=.24*(n-high);
      return (high-low)*gain*sin(PI*t/len)**2*(.8+.2*sin(91*t));
    });
  }
  paper(.28,.57,.33,.22); paper(.61,.5,.23,-.3);
  paper(3.64,1.25,.08,.13); paper(5.38,1.68,.11,.28);
  paper(9.31,1.03,.11,-.1); paper(14.76,.51,.12,0);
  for(const start of [1.06,3.2,4.88,7.1,8.2,10.34,11.8,12,12.14,12.26,12.38,12.51,12.63,13.1,14.8]) {
    paper(start,.021,.19,0);
    note(start,78,.073,.016,0);
  }
  // A light cross-channel room reflection and a clean release before looping.
  for(let i=0;i<mix.length;i++) {
    if(i>11520) mix[i]+=.17*mix[(i-11520)^1];
    mix[i]=Math.tanh(mix[i]*1.3)*Math.min(1,(mix.length-i)/(rate*.86));
  }
  return Buffer.from(mix.buffer);
}
