// Generated from src/spectacle.ts by export-shaders.mjs
#define uTime EyeTime.w
#define uEnergy Light.y
#define uTension Art.w
#define uAspect (Screen.x/Screen.y)
#define uBeat Screen.w
#define uKick Art.z
#define uA PaletteA.rgb
#define uB PaletteB.rgb
float2 glslMod(float2 x,float y){return x-y*floor(x/y);}
float glowLine(float x,float width){return exp(-abs(x)*width);}
// 4x4 ordered dither, the 8-bit way to fake more palette steps.
float bayer(float2 c){c=glslMod(floor(c),4.);
  float2 a=glslMod(c,2.),b=floor(c*.5);
  return (4.*(2.*abs(a.x-a.y)+a.y)+2.*abs(b.x-b.y)+b.y)/16.;}
// Anti-aliased grid lines: widths follow screen derivatives, so the
// receding grid never shimmers at the horizon.
float gridLines(float2 q){float2 f=abs(frac(q-.5)-.5)/max(fwidth(q),float2(1e-4,1e-4));return 1.-min(min(f.x,f.y),1.);}
float3 world(float mode,float2 p,float t){
  float r=length(p),a=atan2(p.y,p.x),v=0.;
  float3 c=float3(0.,0.,0.);
  if(mode<.5){
    float2 q=p;float n=0.;
    for(int i=0;i<5;i++){q=mul(q,float2x2(.8,.6,-.6,.8))*1.8+float2(t*.3,-t*.2);n+=abs(sin(q.x)*sin(q.y))/pow(2.,float(i));}
    c=lerp(uA,uB,sin(p.x*2.+n+t)*.5+.5)*(pow(n*.55,3.)*.45+exp(-r*2.)*.13);
  }else if(mode<1.5){
    for(int i=0;i<5;i++){
      float f=float(i),y=sin(p.x*2.3+t*.4+f*.7)*.24+sin(p.x*5.-t*.3)*.09+.2+f*.11;
      float curtain=glowLine(p.y-y,7.+f*2.)*(.4+.6*pow(abs(sin(p.x*14.+f+t*.2)),3.));
      c+=lerp(uA,uB,f/5.)*curtain*.16;
    }
  }else if(mode<2.5){
    float depth=1./max(.16,r),angle=a*6.3662;
    float rings=pow(.5+.5*cos(depth*5.-t*2.),24.);
    float rays=pow(.5+.5*cos(angle*6.28318),38.);
    c=lerp(uA,uB,.5+.5*sin(depth+t*.2))*(rings*.24+rays*.12)*smoothstep(.14,.38,r)*exp(-r*.3);
  }else if(mode<3.5){
    float2 q=float2(p.x/(abs(p.y+.15)+.3),1./(abs(p.y+.15)+.3));
    float2 grid=abs(frac(q*float2(1.4,1.5)+float2(0.,t*.25))-.5);
    float lattice=exp(-min(grid.x,grid.y)*85.);
    float arches=glowLine(abs(p.x)-(.6+pow(abs(p.y-.2),2.)*.3),28.);
    c=lerp(uA,uB,smoothstep(-1.,1.,p.y))*(lattice*.19+arches*.22)*smoothstep(.05,.2,abs(p.y+.15));
  }else if(mode<4.5){
    float radius=.6+sin(a*7.+t*.3)*.012;
    float corona=exp(-abs(r-radius)*10.)+pow(.5+.5*sin(a*31.+t*.5),8.)*exp(-abs(r-radius)*5.)*.4;
    c=lerp(uA,uB,.5+.5*sin(a*2.+t*.2))*corona*.37;
    c*=smoothstep(radius-.05,radius+.025,r);
    c+=uB*glowLine(p.y,35.)*exp(-abs(p.x)*.7)*.12;
  }else if(mode<5.5){
    float2 q=p;float facets=0.;
    for(int i=0;i<4;i++){
      q=mul(q,float2x2(.866,.5,-.5,.866));
      float f=float(i);facets+=glowLine(abs(frac(q.x*(2.+f*.6)+t*.04)-.5)-.22,95.)*.12;
    }
    c=lerp(uA,uB,.5+.5*sin(p.y*3.+p.x+t*.2))*facets*(.5+.5*sin(r*3.-t*.5));
  }else if(mode<6.5){
    // Outrun horizon: sliced sun over a grid that advances one row per beat.
    float horizon=-.18,d=horizon-p.y;
    float2 s=p-float2(0.,.2);float sr=length(s);
    float slices=frac(s.y*11.-uBeat*.25);
    float cut=step(slices,lerp(0.,.6,smoothstep(.05,-.42,s.y)));
    float sun=smoothstep(.47,.455,sr)*(1.-cut)*step(horizon,p.y);
    c=lerp(uB,uA,smoothstep(-.45,.45,s.y))*sun*(.22+uKick*.08);
    c+=lerp(uA,uB,.5)*exp(-max(0.,sr-.45)*4.)*.07*step(horizon,p.y);
    if(d>0.){
      float z=.28/d;float2 q=float2(p.x*z*1.1,z+uBeat*.5);
      c+=lerp(uB,uA,exp(-z*.08))*gridLines(q)*exp(-z*.07)*smoothstep(0.,.06,d)*(.28+uKick*.2);
    }
    c+=uB*glowLine(p.y-horizon,45.)*(.22+uKick*.1);
  }else if(mode<7.5){
    // Copper bars: painter-ordered raster bars on an eight-beat swing, plus
    // a segmented hi-fi equalizer along the floor line.
    for(int i=0;i<7;i++){
      float f=float(i),y=sin(uBeat*.7854+f*.52)*.5+.18,dy=abs(p.y-y)/.042;
      float bar=step(dy,1.),shade=pow(max(0.,cos(clamp(dy,0.,1.)*1.5708)),.7);
      c=lerp(c,lerp(uA,uB,f/6.)*(.05+shade*.19),bar);
    }
    float u=clamp(p.x/uAspect*.5+.5,0.,.999),column=floor(u*24.);
    float level=BandData[(int)column/4][(int)column%4],h=p.y+1.;
    float cell=step(.14,frac(u*24.))*step(frac(u*24.),.86)*step(frac(h*30.),.66);
    c+=lerp(uA,uB,smoothstep(.0,.6,h))*cell*step(h,level*.42)*.16;
  }else if(mode<8.5){
    // Plasma arcade: chunky pixels, a posterized palette and color cycling
    // that completes one loop every eight beats.
    float2 q=floor(p*42.)/42.;
    float v=sin(q.x*3.+t)+sin((q.y*3.+t)*.8)+sin((q.x+q.y)*2.5+t*.7)+sin(length(q*3.+float2(sin(t*.3),cos(t*.4))*2.)*3.);
    v=frac(v*.125+.5+uBeat*.125+uKick*.03);
    v=floor(v*6.+bayer(p*42.))/6.;
    c=lerp(uA,uB,.5+.5*sin(v*6.28318))*(.012+.075*v*v)*(.55+.45*smoothstep(.2,1.3,r));
  }else{
    // Checker tunnel: advances half a ring per beat with a slow twist.
    float z=.32/max(r,.04),u=a/6.28318*10.+sin(z*.35+t*.6)*.6;
    float s=sin(u*3.14159)*sin((z+uBeat*.5)*6.28318);
    float checker=smoothstep(-fwidth(s),fwidth(s),s);
    c=lerp(uA*.3,uB,checker)*(.025+checker*.11)*smoothstep(.03,.5,r)*exp(-r*.35)*(1.+uKick*.35);
  }
  // Keep a dark, readable pocket behind the performer.
  return c*(.6+uEnergy*.7)*(1.-exp(-r*r*7.)*.48)*(1.-uTension*.35);
}
