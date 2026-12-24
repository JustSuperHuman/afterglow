import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import type { WorldOptions } from './world-kit';

// Everything here counts in `uClock`: beats from the phrase grid, at the chosen
// retro tempo. Every cycle restarts on bar one.
const speck = `float speck(vec3 d,float scale,float share){vec2 p=d.xy/max(.18,-d.z)*scale,i=floor(p),f=fract(p)-.5;if(h21(i)>share)return 0.;vec2 o=(h22(i+3.1)-.5)*.7;float r=length(f-o),b=h21(i+9.7);return exp(-r*r*mix(700.,160.,b*b))*(.4+b)*(.6+.4*sin(uTime*(1.+b*3.)+b*90.));}`;
// Anti-aliased lines: widths follow screen derivatives, so the receding grid never shimmers.
const wires = `float wires(vec2 q,float width){vec2 w=max(fwidth(q),vec2(1e-4)),f=abs(fract(q-.5)-.5)/w;vec2 l=clamp(width-f+.5,0.,1.)*min(vec2(1.),1.4/(w*18.)+.08);return max(l.x,l.y);}`;

// ---------------------------------------------------------------- outrun ---
const palm = (() => {
  const curve = new THREE.CatmullRomCurve3([[0, 0, 0], [.08, 1.2, 0], [.3, 2.5, 0], [.72, 3.7, 0]].map(p => new THREE.Vector3(...p as [number, number, number]))), trunk = new THREE.TubeGeometry(curve, 14, .075, 6).toNonIndexed(), parts: THREE.BufferGeometry[] = [trunk];
  for (let i = 0; i < 11; i++) {
    const leaf = new THREE.PlaneGeometry(.34, 1.9, 2, 9), at = leaf.getAttribute('position'), droop = .75 + (i % 3) * .2;
    for (let v = 0; v < at.count; v++) { const y = at.getY(v) + .95, x = at.getX(v), taper = Math.sin(Math.min(1, y / 1.9 + .12) * Math.PI) ** .7, saw = 1 - .22 * (Math.round(y / .21) % 2); at.setXYZ(v, x * taper * saw, y * .95 - y * y * .42 * droop + Math.abs(x) * -.35, y * .86); }
    leaf.computeVertexNormals(); leaf.rotateY(i / 11 * Math.PI * 2 + .2); leaf.translate(.72, 3.7, 0); parts.push(leaf.toNonIndexed());
  }
  return mergeGeometries(parts)!;
})();
const outrun: WorldOptions = {
  light: [0, 11, -60], rays: .6,
  floor: { radius: 3.5, rough: .2, mirror: 1 },
  volume: `vec4 volume(vec3 ro,vec3 rd){float y=rd.y;vec3 c=mix(mix(uB,vec3(1.,.40,.2),.35)*.20,uA*.045,smoothstep(-.02,.20,y));c=mix(c,vec3(.006,.005,.022),smoothstep(.10,.44,y));
      // Long bars of cloud, lit from below by the sun.
      vec2 q=rd.xz/max(.03,y+.06);float cloud=smoothstep(.50,.74,fbm(vec3(q*vec2(.35,.9)+vec2(uTime*.02,0.),2.)))*smoothstep(0.,.05,y)*smoothstep(.34,.08,y);c=mix(c,mix(uB*.42,uA*.09,smoothstep(.03,.25,y)),cloud*.75);
      vec3 S=normalize(vec3(0.,.150,-1.));float a=acos(clamp(dot(rd,S),-1.,1.));c+=mix(uB,vec3(1.,.6,.35),.4)*(exp(-max(0.,a-.15)*9.5)*.12+exp(-abs(y+.012)*38.)*.20)*(1.+uKick*.35);return vec4(c,1.);}`,
  crisp: `${speck} vec4 crisp(vec3 ro,vec3 rd){vec2 s=vec2(rd.x/-rd.z,rd.y/-rd.z-.150);float r=length(s),R=.172,w=fwidth(r)*1.2+1e-5;if(rd.z>0.)return vec4(0.);
      float disc=smoothstep(R+w,R-w,r),k=s.y/R,slices=fract((k*6.5)-uClock*.25),gap=mix(0.,.62,smoothstep(.15,-1.,k));float e=fwidth(k*6.5)+.004;disc*=mix(1.,smoothstep(gap-e,gap+e,slices),step(.001,gap));
      vec3 sun=mix(mix(uB,vec3(1.,.10,.22),.6)*.85,vec3(1.,.52,.10)*1.25,smoothstep(-.75,.7,k));vec3 sky=vec3(.9,.95,1.)*(speck(rd,22.,.3)+speck(rd,48.,.2)*.5)*smoothstep(.09,.34,rd.y);return vec4(mix(sky,sun*(1.+uKick*.25),disc),disc);}`,
  sets: [
    { name: 'song terrain', geometry: new THREE.PlaneGeometry(1, 1, 150, 104),
      // Its rows are the last few bars of the music: every beat rolls toward the dancer as a ridge.
      pixel: wires,
      functions: `float land(vec2 cell,float ago){float far=abs(cell.x),rise=smoothstep(3.2,15.,far);if(rise<=0.)return 0.;float rock=noise(vec3(cell*.17,2.))*.75+noise(vec3(cell*.41,6.))*.25+h21(cell+.5)*.17;
          float level=heard(clamp((far-3.5)/42.,0.,1.),ago);return rise*(rock*rock*7.4+level*3.3*smoothstep(4.,9.,far)*(1.-smoothstep(30.,60.,far)*.6));}`,
      place: `float step1=uClock*.5,roll=fract(step1),base=floor(step1);vec2 cell=vec2(floor(uv.x*150.+.5)-75.,floor((1.-uv.y)*104.+.5));float z=5.-(104.-cell.y)*1.05+roll*1.05,row=(104.-cell.y)+base;
        float ago=max(0.,(-z-3.))*.105;float h=land(vec2(cell.x,-row),ago)*born((104.-cell.y)/104.);p=vec3(cell.x*1.05,h-.06,z);n=vec3(0.,1.,0.);vData=vec4(cell.x,-row,h,ago);`,
      shade: `vec3 F=normalize(cross(dFdx(vWorld),dFdy(vWorld)));if(F.y<0.)F=-F;float road=smoothstep(3.3,2.9,abs(P.x));vec3 S=normalize(vec3(0.,.15,-1.));vec3 body=vec3(.010,.007,.024)+uA*.05*max(0.,F.y)+mix(uB,vec3(1.,.5,.3),.3)*pow(max(0.,dot(F,S)),1.5)*.35;
        body+=skyAt(reflect(-V,F))*mix(.10,.42,road);float grid=wires(vData.xy,1.05);vec3 wire=mix(uC,uB,smoothstep(0.,6.,vData.z));float wave=exp(-abs(fract(vData.w*.25-uClock*.25+.5)-.5)*14.);
        c=body+wire*grid*(1.-road*.75)*(.75+uKick*.9+smoothstep(.5,5.,vData.z)*.9);float lane=smoothstep(.07,.045,abs(P.x))*step(.5,fract(vData.y*.5))+smoothstep(.05,.03,abs(abs(P.x)-3.));c+=mix(uC,vec3(1.),.3)*lane*(1.1+uKick);fog=.021;` },
    { name: 'palms', count: 24, geometry: palm, double: true, functions: '',
      place: `float side=mod(id,2.)<.5?-1.:1.,k=floor(id*.5),span=7.35*12.;float z=4.-mod(k*7.35-mod(uClock*.525,span)+span*4.,span);float far=born(fract(k*.37));p.x*=side;n.x*=side;float sway=sin(uTime*.9+k)*.018*p.y;p.x+=sway;p*=(1.05+.35*h11(id))*far;p+=vec3(side*4.15,-.05,z);vData=vec4(k,0.,0.,0.);`,
      shade: `vec3 S=normalize(vec3(0.,.16,-1.));float rim=pow(1.-max(0.,dot(N,V)),2.);c=vec3(.007,.006,.018)+mix(uB,vec3(1.,.55,.32),.45)*(max(0.,dot(N,S))*.42+rim*.22)+uC*rim*.10;fog=.021;` },
    { name: 'pylons', count: 12, geometry: (() => { const g = [new THREE.BoxGeometry(.1, 5.4, .1), new THREE.BoxGeometry(.1, 5.4, .1), new THREE.BoxGeometry(9.7, .1, .1)]; g[0].translate(-4.8, 2.7, 0); g[1].translate(4.8, 2.7, 0); g[2].translate(0, 5.4, 0); return mergeGeometries(g.map(x => x.toNonIndexed()))!; })(),
      place: `float span=8.4*12.;float along=mod(id*8.4-mod(uClock*.525,span)+span*4.,span);p.xy*=vec2(1.,born(fract(id*.23)));p.z+=4.-along;if(p.z>-4.5)p.y-=60.;vData=vec4(id,along,0.,0.);`,
      shade: `float level=heard(clamp(vLocal.y/5.4,0.,1.),vData.y*.105),on=step(vLocal.y/5.4,.25+level);c=mix(uC,uB,vLocal.y/5.4)*(.35+on*2.1+uKick*1.1);fog=.022;` },
  ],
};

// ---------------------------------------------------------- copper bars ---
const studio = `
  // Strip lights in a dark studio: what polished metal needs to look like metal.
  vec3 strips(vec3 d){float a=atan(d.y,d.z)/6.28318;float s=smoothstep(.05,.02,abs(a-.17)-.035)*1.5+smoothstep(.03,.01,abs(a+.12)-.008)*.35;return vec3(s)+vec3(.02)+vec3(.09)*max(0.,d.y);}`;
const block = new RoundedBoxGeometry(1, 1, 1, 2, .09);
const copper: WorldOptions = {
  light: [0, 6, -20], rays: .35,
  floor: { radius: 70, rough: .16, mirror: 1.1 },
  volume: `vec4 volume(vec3 ro,vec3 rd){vec2 q=rd.xy/-rd.z;float glow=exp(-dot(q-vec2(0.,.12),q-vec2(0.,.12))*7.);vec3 c=vec3(.004,.004,.009)+mix(uA,uB,.5+.5*sin(q.x*2.+uTime*.2))*glow*.085*(1.+uKick*.6);
      for(int i=0;i<5;i++){float f=float(i)-2.,x=q.x-f*.34-sin(uTime*.21+f)*.10,w=.03+max(0.,.6-q.y)*.13;c+=tone(f*.17+.2)*exp(-x*x/(w*w))*smoothstep(-.35,.6,q.y)*.075*(.6+heard((f+2.)/5.,0.)*1.5);}
      c*=.75+.5*fbm(vec3(q*3.,uTime*.07));return vec4(c,1.);}`,
  sets: [
    { name: 'pipes', count: 7, functions: studio, geometry: (() => { const g = new THREE.CylinderGeometry(.52, .52, 90, 56, 1, true); g.rotateZ(Math.PI / 2); return g; })(),
      place: `float a=uClock*.7854+id*.8976,wide=1.+uTension*-.35+uRelease*.25;vec2 o=vec2(sin(a),cos(a))*vec2(2.75,3.1)*wide;p.x+=(1.-born(id/7.))*(mod(id,2.)*2.-1.)*95.;float yaw=sin(uClock*.3927+id*1.3)*.34,roll=sin(uClock*.19635+id*2.1)*.10;p.xy=rot(roll)*p.xy;n.xy=rot(roll)*n.xy;p.xz=rot(yaw)*p.xz;n.xz=rot(yaw)*n.xz;p.yz+=vec2(3.9,-15.)+o;vData=vec4(id,cos(a),0.,0.);`,
      shade: `vec3 R=reflect(-V,N);float brush=(noise(vec3(vLocal.x*.7,vLocal.y*40.,vLocal.z*40.))-.5)*.10;R=normalize(R+vec3(0.,brush,brush));
        vec3 metal=mix(vec3(.95,.45,.20),tone(vData.x*.143+.02)*1.3,.6);float F=pow(1.-max(0.,dot(N,V)),5.);vec3 env=strips(R)+skyAt(R)*2.;c=env*mix(metal,vec3(1.),F)*1.25;
        float run=exp(-abs(fract(vLocal.x*.045-uClock*.25+vData.x*.09)-.5)*26.);c+=metal*run*(.5+uKick*1.6);c*=.45+.55*smoothstep(-1.,1.,vData.y);fog=.010;` },
    { name: 'equalizer city', count: 1144, functions: studio, geometry: block,
      place: `float col=mod(id,52.),row=floor(id/52.),x=(col-25.5)*1.06,band=abs(col-25.5)/26.;float z=-5.4-row*1.06,ago=row*.25;float level=heard(band,ago),path=smoothstep(1.2,4.,abs(x)+row*.35);
        float h=(.10+level*level*(2.6+min(2.6,abs(x)*.22))*(1.+row*.03)+uImpact*.5*level)*path*born(row/22.*.6+h11(col)*.4)+.03;p.y=(p.y+.5)*h;p.xz*=.90;p+=vec3(x,-.02,z);vData=vec4(band,h,row,level);`,
      shade: `vec3 R=reflect(-V,N);float side=1.-smoothstep(.6,.9,N.y),seg=fract(P.y*4.6),cell=smoothstep(.10,.16,seg)*smoothstep(.90,.84,seg);vec3 hue=mix(uA,uB,smoothstep(.2,1.9,P.y));hue=mix(hue,uC,smoothstep(1.7,3.2,P.y));
        c=vec3(.016,.016,.024)+(strips(R)*.10+skyAt(R)*.5)*(.35+.65*N.y);c+=hue*side*cell*(.05+vData.w*vData.w*1.15)*exp(-vData.z*.05)+hue*(1.-side)*(.04+vData.w*vData.w*2.4)*smoothstep(.1,.5,vData.y);fog=.019;` },
  ],
};

// --------------------------------------------------------- plasma arcade ---
const plasma = `
  // Four waves, posterized to eight steps, cycling once every eight beats.
  float plasma(vec2 q){float t=uClock*.7854;float v=sin(q.x*.31+t)+sin(q.y*.42-t*.5)+sin((q.x+q.y)*.23+t)+sin(length(q-vec2(sin(t*.5)*9.,6.+cos(t*.25)*5.))*.52-t);return fract(v*.125+.5+uClock*.125);}
  float steps(float v,float n){return floor(v*n)/n;}`;
const arcade: WorldOptions = {
  light: [0, 2, -14], rays: .4, portal: .7,
  floor: { radius: 3.6, rough: .25, tiles: 1, mirror: .75 },
  volume: `vec4 volume(vec3 ro,vec3 rd){vec2 q=rd.xy/-rd.z;float r=length(q-vec2(0.,.05));vec3 c=vec3(.004,.003,.010)+mix(uA,uB,.5+.5*sin(uClock*.7854))*(exp(-r*4.)*.13+exp(-r*16.)*.10)*(1.+uKick*.7);return vec4(c,1.);}`,
  sets: [
    { name: 'voxel arena', count: 3200, functions: plasma, geometry: new RoundedBoxGeometry(1, 1, 1, 1, .07),
      place: `float col=mod(id,80.),row=floor(id/80.),a=(col-39.5)*.0418,e=-.42+row*.0405;vec3 dir=vec3(sin(a)*cos(e),sin(e),-cos(a)*cos(e)),right=vec3(cos(a),0.,sin(a)),up=normalize(cross(right,dir))*-1.;
        float raw=plasma(vec2(col,row)),level=steps(raw,8.),band=heard(clamp(abs(col-39.5)/40.,0.,1.),row*.1);float out1=level*2.1+band*1.5*(1.-level*.5)+uKick*.35*step(.8,level);float R=15.5+(1.-born(h21(vec2(col,row))))*26.;
        float size=R*.0395*.94;vec3 q=vec3(p.x*size,p.y*size,p.z*(1.1+out1));vec3 at=dir*(R-out1*.5);p=right*q.x+up*q.y+dir*q.z+at+vec3(0.,2.2,.8);n=right*n.x+up*n.y+dir*n.z;vData=vec4(level,band,col,row);if(at.z>-1.5)p*=0.;`,
      shade: `float face=step(.45,-vLocal.z);vec3 hue=tone(vData.x+uClock*.03125);vec2 f=abs(vUv-.5);float bevel=smoothstep(.5,.40,max(f.x,f.y));float lit=.02+pow(vData.x,3.)*1.1+vData.y*vData.y*.8;
        c=hue*face*lit*bevel*(.75+uKick*.5)+hue*(1.-face)*.045*(1.+vData.x*2.)+skyAt(reflect(-V,N))*.35*pow(1.-max(0.,dot(N,V)),2.);
        // Every other dot, the eight-bit way to fake more colors.
        float dither=mod(floor(vUv.x*6.)+floor(vUv.y*6.),2.);c*=mix(1.,.72+.42*dither,face*.75);fog=.012;` },
    { name: 'sprites', count: 640, functions: plasma, geometry: new RoundedBoxGeometry(1, 1, 1, 1, .1),
      // Little creatures of cubes, each its own symmetric pattern, hopping on the beat.
      place: `float who=floor(id/64.),cell=mod(id,64.);vec2 g=vec2(mod(cell,8.),floor(cell/8.));vec2 m=vec2(min(g.x,7.-g.x),g.y);float beat=floor(uClock),pose=mod(beat+who,2.);
        float on=step(.42,h21(m+vec2(who*13.,who*7.)))*step(.5,m.x+step(1.,g.y)*step(g.y,6.));on=max(on,step(1.5,m.x)*step(2.5,g.y)*step(g.y,5.5));on*=1.-step(1.5,m.x)*step(m.x,2.5)*step(3.5,g.y)*step(g.y,4.5);if(g.y<1.5)on=step(.5,abs(mod(m.x+pose,2.)-0.))*step(.5,m.x);
        float k=fract(uClock),hop=4.*k*(1.-k)*.20,side=mod(who,2.)<.5?-1.:1.,rank=floor(who*.5),size=.15+h11(who)*.05;vec3 at=vec3(side*(3.7+rank*1.75+h11(who+3.)*.8),2.1+mod(rank*1.7,3.4)+hop,-5.2-h11(who+5.)*4.);
        p*=size*.92*on*born(h11(who));p+=vec3((g-3.5)*size,0.);float turn1=sin(uTime*.6+who)*.55;p.xz=rot(turn1)*p.xz;n.xz=rot(turn1)*n.xz;p+=at;vData=vec4(who,on,0.,0.);`,
      shade: `vec3 hue=tone(vData.x*.27+.1);float L=.35+.65*max(0.,dot(N,normalize(vec3(-.3,.6,.7))));c=hue*L*(.62+uKick*.45)+skyAt(reflect(-V,N))*.4+vec3(1.)*pow(max(0.,dot(reflect(-V,N),normalize(vec3(-.3,.7,.6)))),30.)*.5;fog=.010;` },
  ],
};

// -------------------------------------------------------- checker tunnel ---
const bend = `vec2 bend(float z){float d=max(0.,-z-1.);d*=d;return vec2(sin(uClock*.0982)*.0036,cos(uClock*.0785)*.0023+.0006)*d;}`;
const tunnel: WorldOptions = {
  light: [0, 1.35, -50], rays: .9,
  floor: { radius: 3.5, rough: .12, mirror: 1.1 },
  volume: `${bend} vec4 volume(vec3 ro,vec3 rd){vec2 e=bend(-62.);vec3 d=normalize(vec3(e.x,1.35+e.y,-62.)-ro);float a=acos(clamp(dot(rd,d),-1.,1.));vec3 c=vec3(.003,.003,.008)+mix(uC,vec3(1.),.45)*(exp(-a*30.)*1.2+exp(-a*9.)*.06)*(1.+uKick*.8)+uB*.006;return vec4(c,1.);}`,
  sets: [
    { name: 'tiles', count: 2380, functions: bend, geometry: new RoundedBoxGeometry(1, 1, 1, 1, .055),
      place: `float col=mod(id,28.),row=floor(id/28.),step1=uClock*.5,roll=fract(step1),base=floor(step1);float z=7.-(row-roll)*1.16,deep=-z;float parity=mod(col+row+base,2.);float a=(col+.5)/28.*6.28318+deep*.02*sin(uClock*.0491)*2.;
        float band=abs(mod(col+7.,28.)-14.)/14.,level=heard(band,max(0.,deep)*.11),wave=exp(-abs(deep-fract(uClock*.5)*46.)*.55)*uEnergy;float pop=(level*1.05*mix(.35,1.,parity)+wave*.45)*smoothstep(2.,9.,deep);float R=5.3+(1.-born(row/85.))*9.-pop;
        vec3 dir=vec3(cos(a),sin(a),0.),side=vec3(-sin(a),cos(a),0.);vec3 q=vec3(p.x*(R*.2244*.93),p.y*(.34+pop),p.z*1.08);p=side*q.x+dir*(R+.17+pop*.5+q.y)+vec3(0.,1.35,z)+vec3(0.,0.,q.z);p.xy+=bend(p.z);n=side*n.x+dir*n.y+vec3(0.,0.,n.z);vData=vec4(parity,level,deep,wave);`,
      shade: `vec3 R=reflect(-V,N);float F=.04+.96*pow(1.-max(0.,dot(N,V)),5.);vec3 hue=mix(uA,uB,.5+.5*sin(vData.z*.11));vec3 e=mix(vec3(.006,.006,.010),hue*.20,vData.x);vec2 bb=bend(-62.);vec3 L=normalize(vec3(bb.x,1.35+bb.y,-62.)-P);
        c=e*(.35+.9*max(0.,dot(N,L)))+mix(uC,vec3(1.),.4)*max(0.,dot(N,L))*.05+min(skyAt(R),vec3(.5))*F*.45+hue*vData.x*(vData.y*vData.y*1.1+vData.w*vData.w*1.6);c*=mix(1.,.45,smoothstep(8.,50.,vData.z));
        // Light leaks between the tiles.
        float gap=smoothstep(.46,.5,max(abs(vLocal.x),abs(vLocal.z)));c+=uC*gap*(.12+uKick*.9+vData.y*.7);fog=.017;` },
    { name: 'light rings', count: 9, functions: bend, geometry: new THREE.TorusGeometry(4.45, .035, 8, 120),
      place: `float z=-4.-mod(id*8.12-mod(uClock*.58,73.08)+73.08*3.,73.08);p.xy*=1.+uKick*.04;p+=vec3(0.,1.35,z);p.xy+=bend(p.z);p.z-=(1.-born(id/9.))*90.;vData=vec4(id,z,0.,0.);`,
      shade: `c=tone(vData.x*.21)*(1.5+uKick*3.2+uSnare*1.4);fog=.018;` },
  ],
};

export const retroSets = [outrun, copper, arcade, tunnel];
