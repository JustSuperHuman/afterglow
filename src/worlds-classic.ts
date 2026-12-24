import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { WorldOptions } from './world-kit';

const stars = `
  float stars(vec3 d,float scale,float share){vec2 p=d.xy/max(.18,-d.z)*scale,i=floor(p),f=fract(p)-.5;float h=h21(i);if(h>share)return 0.;
    vec2 o=(h22(i+3.1)-.5)*.7;float r=length(f-o),big=h21(i+9.7);return exp(-r*r*mix(2600.,420.,pow(big,6.)))*(.5+big*2.6)*(.65+.35*sin(uTime*(1.+big*3.)+h*900.));}
  vec3 starfield(vec3 d){return vec3(.85,.92,1.)*(stars(d,18.,.3)+stars(d,41.,.22)*.6)+mix(uC,vec3(1.),.4)*stars(d,8.,.14)*1.3;}`;

// ---------------------------------------------------------------- nebula ---
const nebula: WorldOptions = {
  light: [-9, 9, -36], rays: .35, portal: .8,
  volume: `vec4 volume(vec3 ro,vec3 rd){
    vec3 col=vec3(0.);float T=1.,t=13.;vec3 l1=vec3(-11.,9.,-36.),l2=vec3(15.,-3.,-34.);
    float open=.03+.12*exp(-dot(rd.xy-vec2(0.,.02),rd.xy-vec2(0.,.02))*18.);
    for(int i=0;i<34;i++){
      vec3 p=ro+rd*t,q=p*.085+vec3(uTime*.012,0.,uTime*.03);vec3 w=noise4(q*.8).xyz-.5;float n=fbm(q+w*1.5);
      float d=smoothstep(.50+open,.80,n);
      if(d>.004){
        float hue=noise(q*.55+9.),a=1.-exp(-d*1.15);vec3 a1=p-l1,a2=p-l2;
        float g1=1./(1.+dot(a1,a1)*.012),g2=1./(1.+dot(a2,a2)*.014),flash=uKick*uKick*2.4;
        vec3 gas=mix(uA,uB,smoothstep(.38,.62,hue));gas=mix(gas,uC,smoothstep(.62,.8,hue)*.7);
        // Lit from within by two young stars; thick dust keeps its far side dark.
        vec3 lit=gas*(.05+g1*(1.7+flash)+g2*(1.2+uBass*1.6))+mix(gas,vec3(1.),.65)*(g1*g1*(2.6+flash*1.5)+g2*g2*2.);
        col+=T*a*lit*lit*1.6*(1.-d*.45);T*=1.-a*.62;if(T<.02)break;}
      t+=1.05+float(i)*.045;}
    col+=vec3(.004,.006,.016);return vec4(col,T);}`,
  crisp: `${stars}
    vec4 crisp(vec3 ro,vec3 rd){
      vec3 c=vec3(15.5,10.2,-44.),o=ro-c,L=normalize(vec3(-.75,.35,.62));float R=5.4,b=dot(o,rd),h=b*b-dot(o,o)+R*R;vec4 col=vec4(starfield(rd),0.);
      vec3 axis=normalize(vec3(.34,.86,.28));float tr=-dot(o,axis)/dot(rd,axis);vec3 ring=o+rd*tr;float rr=length(ring);
      float band=smoothstep(7.2,7.6,rr)*smoothstep(13.2,12.6,rr)*(.35+.65*noise(vec3(rr*3.1,1.,2.)))*(1.-smoothstep(.0,.16,.16-abs(rr-10.4))*.85);
      float shade=1.;{float bs=dot(ring,L);vec3 off=ring-L*bs;if(bs<0.)shade=smoothstep(R*.94,R*1.04,length(off));}
      vec3 rim=mix(uC,vec3(1.,.92,.85),.5)*band*(.08+.62*shade);
      if(h>0.){float t=-b-sqrt(h);vec3 n=(o+rd*t)/R;float lat=dot(n,axis),day=smoothstep(-.12,.7,dot(n,L)),swirl=noise(vec3(lat*9.,atan(n.x,n.z)*1.2+uTime*.02,3.))*.3;
        vec3 gas=mix(mix(uA,uB,.5+.5*sin(lat*15.+swirl*6.)),vec3(1.,.93,.86),.35+.25*sin(lat*37.+swirl*9.));
        float limb=pow(1.-max(0.,dot(n,-rd)),3.);col=vec4(gas*day*.5+uC*limb*(.15+day*1.1),1.);
        if(tr>t||tr<0.)band=0.;}
      else{float near=length(cross(o,rd))-R;col.rgb+=uC*exp(-near*1.5)*.22*smoothstep(-.4,.6,dot(normalize(o+rd*-b),L));}
      col=mix(col,vec4(rim/max(band,.01),1.),band*.85*step(0.,tr));col.rgb*=mix(col.a,1.,step(col.a,.001));return col;}`,
  sets: [
    { name: 'asteroids', count: 260, flat: true, geometry: new THREE.IcosahedronGeometry(1, 3),
      place: `float lane=seed.z,a=seed.x*6.28318+uTime*(.012+lane*.018),r=8.5+lane*13.;p*=.62+.75*noise(p*1.15+seed.xyz*31.)+.22*noise(p*3.3+seed.yzx*17.);
        vec3 ax=normalize(seed.yzw-.5);float s=uTime*(.1+seed.w*.25)+seed.x*9.,c=cos(s);p=p*c+cross(ax,p)*sin(s)+ax*dot(ax,p)*(1.-c);
        p*=(.09+pow(seed.w,5.)*.85)*born(seed.y);vec3 at=vec3(cos(a)*r,1.6+sin(a*2.+seed.y*3.)*.7+(seed.y-.5)*3.4+sin(a)*2.2,-11.+sin(a)*r*.72);p+=at;if(at.z>-4.&&abs(at.x)<6.)p*=0.;vData=vec4(seed.w,seed.x,0.,0.);`,
      shade: `vec3 L=normalize(vec3(-.6,.55,-.35)),L2=normalize(vec3(.7,-.2,-.3));float rough=.6+.8*noise(vLocal*6.);vec3 rock=mix(vec3(.055,.05,.07),vec3(.12,.1,.1),vData.x)*rough;
        c=rock*(max(0.,dot(N,L))*mix(uA,vec3(1.),.35)*4.2+max(0.,dot(N,L2))*uB*2.+.12);c+=mix(uC,vec3(1.),.2)*pow(1.-max(0.,dot(N,V)),4.)*.28;
        float crack=smoothstep(.055,.0,abs(noise(vLocal*2.3+vData.y*40.)-.5));c+=uB*crack*crack*(.25+uBass*1.7)*step(.7,vData.y);fog=.006;` },
    { name: 'monoliths', count: 18, geometry: new THREE.BoxGeometry(1, 1, 1, 1, 1, 1),
      place: `float side=id<9.?-1.:1.,k=mod(id,9.),a=.32+k*.165;float tall=2.2+seed.y*3.6+k*.25,up=.3+seed.z*2.2+sin(uTime*.35+seed.x*20.)*.18;
        p*=vec3(mix(.42+seed.w*.4,.30,position.y+.5),tall,.26);float lean=(seed.x-.5)*.34;p.xy=rot(lean)*p.xy;p.xz=rot(side*(a+.2))*p.xz;n.xy=rot(lean)*n.xy;n.xz=rot(side*(a+.2))*n.xz;
        p+=vec3(side*(4.6+k*1.55+seed.z),tall*.5+up-(1.-born(k/9.))*14.,-7.5-k*1.5-seed.w*3.);vData=vec4(tall,seed.x,k,side);`,
      shade: `vec3 q=vLocal;float y=(q.y+.5)*vData.x,grain=fbm(P*2.2);vec3 stone=vec3(.026,.025,.036)*(.45+grain*1.2);vec3 L=normalize(vec3(-.45,.6,-.2));
        c=stone*(max(0.,dot(N,L))*uA*2.4+max(0.,dot(N,normalize(vec3(.4,.1,.8))))*.7+.22);vec3 rough=normalize(N+(noise4(P*3.).xyz-.5)*.7);c+=skyAt(reflect(-V,rough))*(.05+.35*pow(1.-max(0.,dot(N,V)),4.));
        // Carved lines light up in time with the song's own spectrum, floor to top.
        if(abs(q.z)>.49||abs(q.x)>.49){float u=abs(q.z)>.49?q.x:q.z,row=floor(y*3.1),on=step(.80,h21(vec2(row,vData.y*91.))),w=.10+.26*h21(vec2(row,vData.y*17.));
          float glyph=smoothstep(.07,.03,abs(fract(y*3.1)-.5))*smoothstep(w+.02,w,abs(u))*on+smoothstep(.035,.018,abs(u))*(.25+1.6*exp(-fract(vData.y-y*.16+uBeat*.25)*5.)),level=heard(clamp(y/vData.x,0.,1.),vData.z*.5);
          c+=tone(vData.y+y*.05)*glyph*(.3+level*2.6+uImpact*2.);}
        fog=.008;` },
  ],
};

// ---------------------------------------------------------------- aurora ---
const ridge = `float ridge(vec2 g){float a=1.-abs(noise(vec3(g*.075,3.))*2.-1.),b=1.-abs(noise(vec3(g*.19,8.))*2.-1.),d=noise(vec3(g*.55,1.)),e=noise(vec3(g*1.4,5.));
    float rise=smoothstep(-15.,-40.,g.y)*(.34+.66*smoothstep(4.,26.,abs(g.x)));return (a*a*8.5+b*a*3.6+d*1.1+e*.35)*rise-.25;}`;
const pine = (() => { const cones = [0, 1, 2, 3].map(i => { const cone = new THREE.ConeGeometry(.42 - i * .085, .62, 7, 1, true); cone.translate(0, .42 + i * .3, 0); return cone; }); const trunk = new THREE.CylinderGeometry(.045, .07, .3, 5); trunk.translate(0, .1, 0); return mergeGeometries([trunk, ...cones])!; })();
const aurora: WorldOptions = {
  light: [-12, 11, -30], rays: .2,
  floor: { radius: 90, rough: .1, ripple: .8, mirror: 1 },
  volume: `vec4 volume(vec3 ro,vec3 rd){
    float up=max(rd.y,0.);vec3 col=mix(vec3(.012,.022,.05),vec3(.002,.004,.014),smoothstep(0.,.5,up))+uA*.03*exp(-up*7.);
    if(rd.y>.015){vec3 sum=vec3(0.);float prior=0.;
      for(int i=0;i<44;i++){
        float f=float(i)/44.,h=9.+pow(f,1.25)*15.;vec3 p=ro+rd*((h-ro.y)/rd.y);if(-p.z>150.)continue;vec2 g=p.xz*.034;
        // Two slow folds of the sheet, then the fine rays that run along it.
        vec2 fold=(noise4(vec3(g*.7,uTime*.018)).xy-.5)*2.4;g+=fold;g.x+=sin(g.y*1.7+uTime*.05)*.5;
        float sheet=1.-abs(noise(vec3(g*1.05,uTime*.02+4.))*2.-1.);sheet=pow(sheet,9.);
        float rays=.45+.95*noise(vec3(g*vec2(15.,5.),uTime*.16));float level=.55+heard(fract(g.x*.35),0.)*1.15;
        float glow=sheet*rays*level*exp(-f*2.3)*smoothstep(0.,.05,f);
        vec3 hue=mix(uA,uB,smoothstep(.10,.55,f));hue=mix(hue,uC,smoothstep(.5,1.,f)*.8);hue=mix(vec3(.75,1.,.92)*max(uA.r,max(uA.g,uA.b)),hue,smoothstep(0.,.1,f));
        prior=mix(prior,glow,.55);sum+=hue*prior;}
      col+=sum*.135*(1.+uRelease*.6+uImpact*.5)*smoothstep(.015,.14,rd.y);}
    return vec4(col,1.);}`,
  crisp: `${stars} vec4 crisp(vec3 ro,vec3 rd){if(rd.y<0.)return vec4(0.);
      vec3 m=normalize(vec3(-.37,.285,-.88));float d=acos(clamp(dot(rd,m),-1.,1.)),r=.034;vec3 col=starfield(rd)*smoothstep(0.,.12,rd.y)*.9;
      vec3 moon=vec3(1.,.96,.9);col+=moon*(exp(-d*24.)*.12+exp(-max(0.,d-r)*150.)*.25);float disc=smoothstep(r,r-.0012,d);
      vec3 face=normalize(rd-m*dot(rd,m)+1e-5)*d/r;float seas=.55+.7*fbm(vec3(face.xy*2.3+4.,2.));return vec4(mix(col,moon*seas*1.7,disc),disc);}`,
  sets: [
    { name: 'mountains', geometry: new THREE.PlaneGeometry(1, 1, 260, 90), functions: ridge,
      place: `vec2 g=vec2((uv.x-.5)*118.,mix(-14.,-66.,uv.y));float e=.32,h=ridge(g);p=vec3(g.x,h*born(.2),g.y);n=normalize(vec3(ridge(g-vec2(e,0.))-ridge(g+vec2(e,0.)),e*2.,ridge(g-vec2(0.,e))-ridge(g+vec2(0.,e))));vData.x=h;`,
      shade: `float fine=fbm(P*1.7);vec3 M=normalize(N+(vec3(noise(P*2.6),.5,noise(P*2.6+9.))-.5)*.5);float snow=smoothstep(.5,.74,M.y+fine*.28-.1+vData.x*.012);vec3 rock=vec3(.028,.032,.045)*(.6+fine),ice=vec3(.34,.40,.5);
        vec3 body=mix(rock,ice,snow);float moon=max(0.,dot(M,normalize(vec3(-.5,.42,-.1))));
        vec3 sky=skyAt(vec3(N.x*.35+V.x*-.2,.32,-.9));c=body*(moon*vec3(.62,.72,.95)*.42+(.25+.75*M.y)*(min(sky,vec3(.9))*1.1+uA*.05)+.012);fog=.0075;` },
    { name: 'pines', count: 420, geometry: pine, flat: true,
      place: `float side=seed.x<.5?-1.:1.,depth=seed.y;vec2 g=vec2(side*(6.4+pow(seed.z,1.2)*34.+depth*3.),-11.-depth*9.);float size=(.55+seed.w*.95)*born(depth*.8+seed.z*.2);p*=vec3(size*1.05,size*1.5,size*1.05);p.xz=rot(seed.w*6.)*p.xz;
        p.x+=sin(uTime*.7+g.x)*.012*p.y*p.y;p+=vec3(g.x,-.12,g.y);vData=vec4(seed.w,0.,0.,0.);`,
      shade: `float snow=smoothstep(.15,.75,N.y+noise(P*7.)*.4);vec3 sky=skyAt(vec3(N.x*.3,.35,-.9));c=mix(vec3(.010,.018,.022),vec3(.24,.3,.38),snow*.8)*(min(sky,vec3(.9))*1.1+vec3(.03,.045,.07)+max(0.,dot(N,normalize(vec3(-.5,.42,-.1))))*vec3(.22,.27,.36));fog=.010;` },
  ],
};

// ------------------------------------------------------------ hyperspace ---
const gateRing = (() => { const shape = [[0, 0], [.34, .05], [.42, .26], [.34, .47], [0, .52], [-.1, .26]].map(([x, y]) => new THREE.Vector2(4.75 + x, y - .26)); const ring = new THREE.LatheGeometry([...shape, shape[0]], 96); ring.rotateX(Math.PI / 2); return ring; })();
const hyperspace: WorldOptions = {
  light: [0, 1.35, -60], rays: 1,
  floor: { radius: 3.5, rough: .2, mirror: .9 },
  volume: `float shell(vec3 ro,vec3 rd,float R,float seed,float speed,out float z){
      vec2 o=ro.xy-vec2(0.,1.35);float a=max(dot(rd.xy,rd.xy),1e-5),b=dot(o,rd.xy),h=b*b-a*(dot(o,o)-R*R);float t=(-b+sqrt(max(h,0.)))/a;vec3 P=vec3(o,ro.z)+rd*t;z=-P.z;
      float ang=atan(P.y,P.x)+z*.016*(1.+seed*.2)+uTime*.05;vec3 q=vec3(cos(ang)*3.4,sin(ang)*3.4,P.z*.035-uTime*speed)+seed*5.;
      float strands=noise(q*vec3(3.2,3.2,1.))*.6+noise(q*vec3(8.,8.,1.6)+4.)*.4,cloud=fbm(q*vec3(.9,.9,1.4)+(noise4(q*.7).xyz-.5)*1.2);
      return pow(strands,3.4)*2.6*smoothstep(.34,.7,cloud)+pow(cloud,5.)*1.6;}
    vec4 volume(vec3 ro,vec3 rd){
      vec3 col=vec3(0.);float z,core=max(0.,-rd.z);float w=length(rd.xy-vec2(0.,-.02)/1.);
      float s1=shell(ro,rd,5.4,1.,1.5,z);col+=mix(uB,uA,exp(-z*.02))*s1*exp(-z*.012)*smoothstep(0.,9.,z)*1.15;
      float s2=shell(ro,rd,9.5,2.,1.0,z);col+=mix(uA,uC,exp(-z*.012))*s2*exp(-z*.007)*smoothstep(0.,14.,z)*.95;
      float s3=shell(ro,rd,17.,3.,.7,z);col+=uB*s3*exp(-z*.004)*.6;
      // The way out: a hard light at the far end that swells on the kick.
      col+=mix(uC,vec3(1.),.6)*(exp(-w*w*900.)*3.2+exp(-w*15.)*(.42+uKick*.5)+exp(-w*5.)*.08);
      return vec4(col*(1.+uRelease*.45),1.);}`,
  sets: [
    { name: 'streaks', count: 1100, additive: true, geometry: new THREE.BoxGeometry(1, 1, 1),
      place: `float a=seed.y*6.28318+uTime*.03,r=2.7+pow(seed.z,1.5)*10.,speed=34.+seed.w*30.,z=-91.+mod(seed.x*96.+uTime*speed*.55,96.);float len=(1.2+seed.w*3.+uEnergy*5.+uImpact*7.)*(.4+.6*uMotion);
        p*=vec3(.011+seed.w*.016,.011+seed.w*.016,len)*born(seed.w);p+=vec3(cos(a)*r,1.35+sin(a)*r,z);vData=vec4(seed.w,seed.z,z,0.);`,
      shade: `float tail=smoothstep(-.5,.5,vLocal.z);c=mix(tone(vData.y*.6),vec3(1.),.45)*(2.2+uTreble*3.)*tail*tail*smoothstep(-96.,-60.,vData.z);fog=.012;` },
    { name: 'gates', count: 11, geometry: gateRing,
      place: `float z=-93.+mod(id*9.+uBeat*4.5,99.);float spin=uBeat*.05*(mod(id,2.)*2.-1.)+id*.7;p.xy=rot(spin)*p.xy;n.xy=rot(spin)*n.xy;p.xy*=.86+.05*uKick;p+=vec3(0.,1.35,z);p.z=mix(p.z,p.z-60.,1.-born(id/11.));vData=vec4(id,spin,z,0.);`,
      shade: `float ang=atan(vLocal.y,vLocal.x)/6.28318,cell=fract(ang*24.),panel=smoothstep(.04,.08,cell)*smoothstep(.96,.92,cell);float rim=length(vLocal.xy);vec3 R=reflect(-V,N);
        c=vec3(.035,.037,.05)*(.5+.5*N.z)+skyAt(R)*(.12+.5*pow(1.-max(0.,dot(N,V)),3.))*mix(.5,1.,panel);
        float inner=smoothstep(4.80,4.74,rim),lamps=panel*step(.62,h21(vec2(floor(ang*24.),vData.x)))*step(5.02,rim)*smoothstep(.03,.0,abs(vLocal.z)-.09);
        float sweep=pow(.5+.5*cos((ang*2.-uBeat*.5)*6.28318),6.);c+=tone(vData.x*.19)*(inner*(1.6+uKick*3.)+lamps*(1.+sweep*4.));fog=.018;` },
  ],
};

// ------------------------------------------------------------- cathedral ---
/** A pointed arch across \`span\`, springing at \`base\`, as points in x and y. */
const arch = (span: number, base: number, steps = 14) => { const half = span / 2, left = Array.from({ length: steps + 1 }, (_, i) => { const a = Math.PI - i / steps * Math.PI / 3; return new THREE.Vector3(half + Math.cos(a) * span, base + Math.sin(a) * span, 0); }); return [...left, ...left.slice(0, -1).reverse().map(p => new THREE.Vector3(-p.x, p.y, 0))]; };
const rib = (points: THREE.Vector3[], radius: number, sides = 6) => new THREE.TubeGeometry(new THREE.CatmullRomCurve3(points, false, 'centripetal'), 56, radius, sides);
const spring = 4.3, nave = 7.6, aisle = 5, bayDepth = 3.4;
const column = (() => {
  const parts: THREE.BufferGeometry[] = [], add = (g: THREE.BufferGeometry, x: number, y: number, z: number) => { g.translate(x, y, z); parts.push(g); };
  add(new THREE.CylinderGeometry(.2, .2, spring, 12), 0, spring / 2, 0);
  for (let i = 0; i < 6; i++) { const a = i / 6 * Math.PI * 2; add(new THREE.CylinderGeometry(.075, .075, spring, 8), Math.cos(a) * .25, spring / 2, Math.sin(a) * .25); }
  add(new THREE.CylinderGeometry(.36, .5, .34, 8), 0, .17, 0); add(new THREE.CylinderGeometry(.5, .56, .16, 8), 0, .08, 0); add(new THREE.CylinderGeometry(.5, .3, .42, 8), 0, spring - .1, 0); add(new THREE.CylinderGeometry(.54, .5, .12, 8), 0, spring + .15, 0);
  return mergeGeometries(parts.map(g => g.toNonIndexed()))!;
})();
const shift = (g: THREE.BufferGeometry, x: number, y = 0, z = 0) => { g.translate(x, y, z); return g; };
const vaults = (() => {
  const parts: THREE.BufferGeometry[] = [], wide = nave / 2 + aisle / 2;
  const across = (span: number, x: number, radius: number) => parts.push(shift(rib(arch(span, spring), radius), x));
  across(nave, 0, .15); across(aisle, -wide, .12); across(aisle, wide, .12);
  for (const x of [-nave / 2, nave / 2]) { const g = rib(arch(bayDepth, spring), .1); g.rotateY(Math.PI / 2); parts.push(shift(g, x, 0, -bayDepth / 2)); }
  // Diagonal ribs meet at the crown of each bay.
  for (const s of [-1, 1]) { const points = arch(nave, spring).map(p => new THREE.Vector3(p.x, p.y, s * p.x / nave * bayDepth - bayDepth / 2)); parts.push(rib(points, .07)); }
  return mergeGeometries(parts.map(g => g.toNonIndexed()))!;
})();
const neon = (() => {
  const parts: THREE.BufferGeometry[] = [], wide = nave / 2 + aisle / 2, trace = (span: number, x: number, z: number, radius: number) => parts.push(shift(rib(arch(span - .34, spring), radius, 5), x, 0, z));
  trace(nave, 0, .1, .022); trace(aisle, -wide, .1, .018); trace(aisle, wide, .1, .018);
  for (const x of [-nave / 2 - .33, -nave / 2 + .33, nave / 2 - .33, nave / 2 + .33]) { const g = new THREE.CylinderGeometry(.018, .018, spring - .7, 5); parts.push(shift(g, x, spring / 2 + .1, .1)); }
  return mergeGeometries(parts.map(g => { const flat = g.toNonIndexed(); return flat; }))!;
})();
const glass = `float leaded(vec2 q,out float id){vec2 i=floor(q),f=fract(q);float a=9.,b=9.;for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){vec2 g=vec2(x,y),o=h22(i+g),r=g+o-f;float d=dot(r,r);if(d<a){b=a;a=d;id=h21(i+g+4.);}else if(d<b)b=d;}return sqrt(b)-sqrt(a);}`;
const cathedral: WorldOptions = {
  light: [0, 8, -58], rays: .8,
  floor: { radius: 70, rough: .22, ripple: .12, mirror: 1 },
  volume: `vec4 volume(vec3 ro,vec3 rd){vec3 c=vec3(.004,.005,.012);vec3 d=normalize(vec3(0.,7.,-46.)-ro);float a=max(0.,dot(rd,d));
      c+=mix(uC,uB,.4)*(pow(a,60.)*.30+pow(a,9.)*.05)*(1.+uKick*.5);
      // Lit dust hangs in the nave.
      float t=5.,dust=0.;for(int i=0;i<14;i++){vec3 p=ro+rd*t;dust+=fbm(p*vec3(.35,.5,.35)+vec3(0.,-uTime*.03,uTime*.05))*exp(-t*.03);t+=2.6;}
      c+=mix(uA,uB,.5+.5*rd.x)*dust*.0052*(1.+uEnergy);return vec4(c,1.);}`,
  sets: [
    { name: 'columns', count: 64, geometry: column,
      place: `float bay=floor(id/4.),k=mod(id,4.);float x=k<1.?-3.8:k<2.?3.8:k<3.?-8.8:8.8,order=bay/16.;p+=vec3(x,-(1.-born(order))*9.,-3.4-bay*3.4);vData=vec4(bay,x,0.,0.);`,
      shade: `vec3 stone=vec3(.075,.073,.09)*(.55+.65*fbm(P*vec3(1.6,.6,1.6)))*(.8+.2*step(.04,fract(P.y*1.15)));float inward=max(0.,dot(N,normalize(vec3(-vData.y,1.2,0.))));
        float bay=heard(fract(vData.x*.13),vData.x*.25);vec3 L=tone(vData.x*.11);c=stone*(inward*L*(1.1+bay*3.2)+max(0.,N.z)*.42+uC*.18*max(0.,-N.z)*4.+.05);
        c+=skyAt(reflect(-V,N))*pow(1.-max(0.,dot(N,V)),4.)*.5;c+=L*pow(1.-max(0.,dot(N,V)),3.)*(.1+bay*.35);fog=.016;` },
    { name: 'vaults', count: 16, geometry: vaults,
      place: `p.z+=-3.4-id*3.4;p.y+=(1.-born(id/16.))*12.;vData=vec4(id,0.,0.,0.);`,
      shade: `vec3 L=tone(vData.x*.11);float bay=heard(fract(vData.x*.13),vData.x*.25);vec3 stone=vec3(.08,.078,.095)*(.6+.5*noise(P*2.));c=stone*(max(0.,-N.y)*L*(.9+bay*2.6)+max(0.,N.z)*.4+.05)+L*pow(1.-max(0.,dot(N,V)),3.)*.12;fog=.016;` },
    { name: 'neon', count: 16, geometry: neon,
      place: `p.z+=-3.4-id*3.4;p.y+=(1.-born(id/16.))*12.;vData=vec4(id,0.,0.,0.);`,
      // Light runs down the nave toward the dancer, one bay on every half beat.
      shade: `float wave=fract((vData.x+uBeat*2.)/8.),run=exp(-wave*5.),bay=heard(fract(vData.x*.13),vData.x*.25);c=tone(vData.x*.11)*(.55+bay*2.2+run*3.4+uImpact*3.);fog=.02;` },
    { name: 'windows', count: 32, geometry: new THREE.PlaneGeometry(1, 1), double: true, transparent: true, order: 1, functions: glass,
      place: `float side=mod(id,2.)<.5?-1.:1.,bay=floor(id*.5);p=vec3(side*11.4,3.7+p.y*6.4,-5.1-bay*3.4+p.x*2.5);n=vec3(-side,0.,0.);vData=vec4(bay,side,0.,0.);`,
      shade: `vec2 q=(vUv-.5)*vec2(2.5,6.4);float w=1.02,top=q.y-1.35,a=max(length(vec2(q.x-w,max(top,0.)))-w*2.,length(vec2(q.x+w,max(top,0.)))-w*2.);float inside=top>0.?a:abs(q.x)-w;inside=max(inside,-q.y-2.95);if(inside>0.)discard;
        float pane,e=leaded(q*2.1+vData.x*7.,pane),lead=smoothstep(.03,.09,e)*smoothstep(.035,.06,abs(q.x))*smoothstep(.04,.07,abs(abs(fract(q.y*.62)-.5)-.0));
        float level=heard(clamp(vUv.y,0.,1.),vData.x*.25);vec3 g=tone(pane*.8+vData.x*.09);g=mix(g,g*g*1.4,.5);c=g*lead*(.32+level*2.1+uKick*.35)*(.5+pane*.9)*smoothstep(0.,.08,-inside)*born(vData.x/16.);fog=.012;` },
    { name: 'rose window', geometry: new THREE.CircleGeometry(1, 96), transparent: true, order: 1, functions: glass,
      place: `p=vec3(p.xy*5.2*born(.6)+vec2(0.,8.2),-58.);n=vec3(0.,0.,1.);`,
      shade: `vec2 q=(vUv-.5)*2.;float r=length(q),a=atan(q.y,q.x)/6.28318+uTime*.003;float ringA=floor(r*4.),n=ringA<1.?6.:ringA<2.?12.:24.,petal=fract(a*n+.5*mod(ringA,2.))-.5,id=floor(a*n+.5*mod(ringA,2.));
        float lead=smoothstep(.5,.44,abs(petal))*smoothstep(.0,.05,abs(fract(r*4.)-.0))*smoothstep(1.,.95,fract(r*4.))*smoothstep(1.,.97,r);float level=heard(r,h11(id+ringA*7.)*.5);
        float bloomed=smoothstep(.5,.0,length(vec2(petal*1.5,fract(r*4.)-.5)));c=tone(ringA*.21+h11(id)*.14)*lead*(.45+bloomed*1.2+level*2.6+uKick*1.2);fog=.004;` },
    { name: 'shafts', count: 26, additive: true, double: true, order: 5, geometry: new THREE.PlaneGeometry(1, 1, 1, 8),
      place: `float side=mod(id,2.)<.5?-1.:1.,bay=floor(id*.5);float u=.5-position.y;vec3 from=vec3(side*11.2,6.4,-5.1-bay*3.4),to=vec3(side*1.2,0.,-3.2-bay*3.4);p=mix(from,to,u);p+=vec3(0.,1.,0.)*position.x*(2.1+u*1.6);n=vec3(0.,0.,1.);vData=vec4(bay,u,position.x,side);`,
      shade: `float level=heard(.35,vData.x*.25),soft=smoothstep(.5,.1,abs(vData.z)),dust=.35+.95*fbm(P*vec3(.8,.8,.8)+vec3(uTime*.05,-uTime*.03,0.));c=tone(vData.x*.11+.1)*soft*dust*exp(-vData.y*1.5)*(.10+level*.24+uImpact*.2)*born(vData.x/13.);fog=.02;` },
  ],
};

// ------------------------------------------------------------- black sun ---
const blackSun: WorldOptions = {
  light: [0, 7.7, -31], rays: .7,
  detail: 1.5, floor: { radius: 90, rough: .06, ripple: .35, mirror: 1.1 },
  volume: `// A ray bent by a black hole, crossing the disk of gas around it, lensed over the top and under the bottom.
    vec4 volume(vec3 ro,vec3 rd){
      vec3 C=vec3(0.,uClipZ<1e5?3.3:7.7,-31.);float rs=1.42;mat2 tilt=rot(-.21);vec3 p=ro-C,v=rd;p.yz=rot(-.045)*p.yz;v.yz=rot(-.045)*v.yz;p.xy=tilt*p.xy;v.xy=tilt*v.xy;
      float skip=max(0.,-dot(p,v)-17.);p+=v*skip;vec3 col=vec3(0.);float T=1.;vec3 h=cross(p,v);float h2=dot(h,h),lit=1.+uKick*.5+uRelease*.35;bool gone=false;
      for(int i=0;i<76;i++){
        float r=length(p);if(r<rs){gone=true;break;}if(r>19.&&dot(p,v)>0.)break;
        float dt=clamp((r-rs)*.16,.05,1.15);vec3 a=-1.5*rs*h2*p/pow(r,5.);vec3 next=p+v*dt+.5*a*dt*dt;
        if(p.y*next.y<0.){float k=p.y/(p.y-next.y);vec3 q=mix(p,next,k);float d=length(q.xz);
          if(d>3.2&&d<12.6){
            float spin=uTime*2.6*pow(d,-1.5)*3.,ang=atan(q.z,q.x);vec3 w=vec3(cos(ang+spin)*d*.62,sin(ang+spin)*d*.62,d*1.7);
            float gas=fbm(w*vec3(1.5,1.5,1.9)+uTime*.05)*.8+noise(vec3(d*3.1,1.,uTime*.1))*.2;float edge=smoothstep(3.2,3.9,d)*smoothstep(12.6,5.,d);
            float body=smoothstep(.36,.70,gas)*edge;float heat=pow(3.7/d,1.7);
            // Gas coming toward us shines brighter than gas going away.
            vec3 flow=normalize(vec3(-q.z,0.,q.x));float beam=pow(clamp(1.+dot(flow,-v)*.62,.2,2.),2.6);
            vec3 fire=mix(mix(uB,uA,smoothstep(.12,.5,heat)),vec3(1.,.95,.88),smoothstep(.5,1.05,heat)*.85);float level=heard(clamp((d-3.7)/9.,0.,1.),0.);
            col+=T*fire*body*heat*beam*(1.7+level*2.2)*lit;T*=1.-body*.72;}}
        // Hot haze close in, and the corona streaming off the poles.
        float haze=exp(-abs(p.y)*1.5)*smoothstep(12.,4.,r)*smoothstep(rs*1.5,rs*2.4,r);col+=T*mix(uB,uC,.35)*haze*.030*dt*lit;
        v=normalize(v+a*dt);p=next;}
      if(!gone){vec3 back=v;back.xy=transpose(tilt)*back.xy;back.yz=rot(.045)*back.yz;float n=fbm(back*3.1+4.),m=fbm(back*6.+vec3(9.,2.,uTime*.01));col+=T*(mix(uA,uB,smoothstep(.35,.65,m))*pow(n,6.)*.55+vec3(.002,.003,.008));}
      else T=0.;
      // A thin ring of light that has circled the hole.
      vec3 d=normalize(C-ro);float ang=acos(clamp(dot(rd,d),-1.,1.)),ring=atan(rs*2.62/length(C-ro));col+=mix(uC,vec3(1.),.6)*exp(-abs(ang-ring)*420.)*.9*lit;
      vec2 s=rd.xy/-rd.z-d.xy/-d.z;float az=atan(s.y,s.x),rays=pow(noise(vec3(cos(az)*4.,sin(az)*4.,uTime*.05)),3.);col+=uA*rays*exp(-max(0.,ang-ring)*9.)*step(ring*.98,ang)*(.22+uBass*.45);
      return vec4(col,T);}`,
  crisp: `${stars} vec4 crisp(vec3 ro,vec3 rd){vec3 d=normalize(vec3(0.,uClipZ<1e5?3.3:7.7,-31.)-ro);float ang=acos(clamp(dot(rd,d),-1.,1.));return vec4(starfield(rd)*smoothstep(.2,.4,ang)*.8,0.);}`,
  sets: [
    { name: 'shards', count: 240, flat: true, geometry: new THREE.OctahedronGeometry(1, 0),
      place: `float lane=seed.x,r=7.+lane*17.,a=seed.y*6.28318+uTime*.35*pow(r,-.5)*(1.);vec3 ax=normalize(seed.zwx-.5);float s=uTime*(.15+seed.w*.4)+seed.x*20.,c=cos(s);p*=vec3(.3+seed.z*.5,1.+seed.w*1.8,.3+seed.x*.4);p=p*c+cross(ax,p)*sin(s)+ax*dot(ax,p)*(1.-c);
        p*=(.05+pow(seed.w,4.)*.5)*born(seed.y);vec3 o=vec3(cos(a)*r,(seed.z-.5)*1.5+uKick*.12*(seed.w-.5),sin(a)*r);o.xy=rot(.16)*o.xy;vec3 at=o+vec3(0.,3.4,-17.);if(at.z>-4.5&&abs(at.x)<6.)p*=0.;p+=at;vData=vec4(seed.w,0.,0.,0.);`,
      shade: `vec3 S=normalize(vec3(0.,uClipZ<1e5?3.3:7.7,-31.)-P);float back=pow(1.-max(0.,dot(N,V)),2.5);vec3 R=reflect(-V,N);c=vec3(.006,.006,.009)+skyAt(R)*.42+mix(uB,uC,.4)*max(0.,dot(N,S))*.55+uA*back*(.12+uBass*.4);fog=.004;` },
  ],
};

// ---------------------------------------------------------- prism garden ---
const crystal = (() => { const profile = [[.0, 0], [.40, 0], [.50, .1], [.46, .74], [.0, 1]].map(([x, y]) => new THREE.Vector2(x, y)); const g = new THREE.LatheGeometry(profile, 6); return g; })();
const prism = (() => { const g = new THREE.CylinderGeometry(1.5, 1.5, .9, 3, 1); g.rotateX(Math.PI / 2); g.rotateZ(Math.PI); return g; })();
const glassy = `
  // Light bends a little differently for each color on its way through.
  vec3 through(vec3 V,vec3 N,float bend){return vec3(skyAt(refract(-V,N,1./(bend-.035))).r,skyAt(refract(-V,N,1./bend)).g,skyAt(refract(-V,N,1./(bend+.05))).b);}
  // Tall windows of light around the garden, so facets have something to catch.
  vec3 panes(vec3 d){float a=atan(d.x,d.z)/6.28318;return vec3(1.)*(smoothstep(.03,.015,abs(a-.10)-.012)*smoothstep(-.1,.25,d.y)*1.5+smoothstep(.05,.02,abs(a+.21)-.03)*smoothstep(0.,.5,d.y)*.8)+tone(a+.3)*smoothstep(.35,.95,d.y)*.35;}`;
const garden: WorldOptions = {
  light: [0, 5, -9.4], rays: .5,
  floor: { radius: 80, rough: .28, ripple: .1, mirror: .95 },
  volume: `vec4 volume(vec3 ro,vec3 rd){
      vec3 c=mix(uB*.022,uA*.006,smoothstep(-.1,.45,rd.y))+vec3(.002,.003,.008);float t=7.,sum=0.;vec3 tint=vec3(0.);
      for(int i=0;i<22;i++){vec3 p=ro+rd*t;
        // Shafts fall through a broken roof onto the crystals.
        vec2 g=p.xz*.20+p.y*vec2(.095,.02);float beam=smoothstep(.56,.80,noise(vec3(g*1.35,uTime*.03)))*smoothstep(11.,3.,p.y);
        float mist=smoothstep(.35,.8,fbm(p*.26+vec3(uTime*.03,0.,0.)))*exp(-max(0.,p.y)*.36);tint+=mix(uA,uC,noise(vec3(g*.7,3.)))*beam*.022*exp(-t*.03)*(1.+uKick*.6);sum+=mist*.007*exp(-t*.02);t+=1.5;}
      c+=tint+mix(uB,uC,.35)*sum*(.8+uEnergy);return vec4(c,1.);}`,
  sets: [
    { name: 'crystals', count: 460, flat: true, geometry: crystal,
      place: `float group=floor(id/11.),k=mod(id,11.);vec2 g=h22(vec2(group,3.));float side=mod(group,2.)<.5?-1.:1.,deep=h11(group+.5);vec2 at=vec2(side*(3.1+pow(g.x,1.25)*17.*(.35+deep*.65)),-3.4-deep*20.);if(deep>.62)at.x*=.55;
        float main=k<.5?1.:.28+.5*seed.x,size=(1.25+g.y*2.6+deep*1.9)*main,fat=.26+.13*seed.y;float a=seed.z*6.28318,out1=(k<.5?.08:.35+.45*seed.w);vec2 dir=vec2(cos(a),sin(a));
        float level=heard(fract(group*.171),.12*k),grow=born(deep*.6+seed.w*.4)*(1.+level*.16+uImpact*.08);p*=vec3(size*fat,size*grow,size*fat);
        p.xy=rot(-out1*dir.x)*p.xy;p.yz=rot(out1*dir.y)*p.yz;p.xz+=dir*size*.12*step(.5,k);p+=vec3(at.x,-.12,at.y);vData=vec4(fract(group*.171),level,seed.y,size);`,
      functions: glassy,
      shade: `float F=.05+.95*pow(1.-max(0.,dot(N,V)),4.6);vec3 hue=tone(vData.x+vLocal.y*.13);vec3 glass=through(V,N,1.42)*mix(vec3(.7),hue*1.4,.7);
        // A second face shows faintly from inside.
        vec3 inner=through(V,normalize(N+vec3(.45*sin(vLocal.y*9.+vData.z*20.),.2,.3)),1.3)*hue;float edge=fract(vUv.x*6.);edge=min(edge,1.-edge)/max(fwidth(vUv.x*6.),1e-4);float line1=exp(-edge*.75);
        float heart=exp(-length(vLocal.xz)*2.)*(1.-vLocal.y*.6);c=glass*.6+inner*.32+(skyAt(reflect(-V,N))+panes(reflect(-V,N))*(.12+hue*.5))*(F*1.3+.10);float facet=.35+.65*fract(dot(N,vec3(3.1,1.7,2.3)));c+=hue*(.018+heart*heart*(.10+vData.y*1.9)*facet+line1*(.30+vData.y*1.1));
        float glint=pow(max(0.,dot(reflect(-V,N),normalize(vec3(-.4,.75,-.35)))),70.);c+=vec3(1.)*glint*2.6;c*=.35+.65*smoothstep(-.05,.5,vLocal.y+.2);fog=.018;` },
    { name: 'spectrum light', geometry: new THREE.PlaneGeometry(1, 1), additive: true, order: 4,
      place: `p=vec3(p.xy*vec2(60.,17.)+vec2(0.,uClipZ<1e5?3.35:4.75),-9.4);n=vec3(0.,0.,1.);`,
      // White light in from the left, the song's own spectrum out to the right.
      shade: `vec2 q=(vUv-.5)*vec2(60.,17.);float open=born(.5);float into=q.y-q.x*.17-.12,beam=line(into,26.)*1.3+line(into,5.)*.16;c+=vec3(1.)*beam*step(q.x,-.35)*smoothstep(-30.,-3.,q.x)*open*(.75+uEnergy*.5);
        if(q.x>.35){float s=(q.y+q.x*.055)/(q.x*.36+.02),k=clamp(.5-s*.5,0.,1.),in1=smoothstep(1.06,.96,abs(s));vec3 rainbow=clamp(abs(fract(k*.80+vec3(0.,.667,.333))*6.-3.)-1.,0.,1.);float level=heard(k,q.x*.05);
          c+=rainbow*rainbow*in1*(.05+level*.62)*exp(-q.x*.06)*open*(.8+.2*sin(k*90.));}
        fog=.002;` },
    { name: 'prism', geometry: prism, flat: true, functions: glassy,
      place: `p*=born(.55);p.xz=rot(sin(uTime*.18)*.28)*p.xz;p.xy*=1.+uKick*.03;p*=.78;p+=vec3(0.,uClipZ<1e5?3.35:4.75,-9.4);`,
      shade: `float F=.06+.94*pow(1.-max(0.,dot(N,V)),4.);c=min(through(V,N,1.5),vec3(.25))*.5+panes(reflect(-V,N))*(F+.06)*.5;vec2 q=vLocal.xy;float e=1e3;for(int i=0;i<3;i++){float a=float(i)*2.0944-1.5708;e=min(e,.75-dot(q,vec2(cos(a),sin(a))));}
        c+=mix(vec3(1.),uC,.4)*(exp(-max(e,0.)*24.)*(1.3+uKick*2.)+.012)+tone(q.x*.3+q.y*.2)*.05*(1.+uEnergy);fog=.002;` },
  ],
};

export const classicWorlds = [nebula, aurora, hyperspace, cathedral, blackSun, garden];
