import numpy as np, scipy.signal as ss, scipy.io.wavfile as wf
SR=44100; BPM=120; B=60/BPM; DUR=15.0; N=int(SR*DUR)
rng=np.random.default_rng(7)
L=np.zeros(N); R=np.zeros(N); DL=np.zeros(N); DR=np.zeros(N)
def add(sig,t,gl=1.0,gr=None,d=False):
    i=int(t*SR); 
    if i>=N: return
    s=sig[:N-i]; A,Bb=(DL,DR) if d else (L,R); A[i:i+len(s)]+=s*gl; Bb[i:i+len(s)]+=s*(gl if gr is None else gr)
def env(n,a,d):
    t=np.arange(n)/SR; e=np.minimum(t/a,1) if a>0 else np.ones(n); return e*np.exp(-t/d)
def lp(x,f,o=2): b,a=ss.butter(o,f/(SR/2)); return ss.lfilter(b,a,x)
def hp(x,f,o=2): b,a=ss.butter(o,f/(SR/2),'high'); return ss.lfilter(b,a,x)
def bp(x,f1,f2): b,a=ss.butter(2,[f1/(SR/2),f2/(SR/2)],'band'); return ss.lfilter(b,a,x)
def saw(f,n,det=0):
    t=np.arange(n)/SR; ph=(f*(1+det)*t)%1; return 2*ph-1
def midi(m): return 440*2**((m-69)/12)
DROP=2.0; END=14.0
# --- drums
kn=int(0.45*SR); t=np.arange(kn)/SR
f=50+110*np.exp(-t/0.04); kick=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t/0.28)
kick[:300]+=rng.normal(0,0.3,300)*np.exp(-np.arange(300)/60); kick=np.tanh(kick*1.6)
cn=int(0.25*SR); clap=bp(rng.normal(0,1,cn),900,3500)*env(cn,0.001,0.06)
for k in (0.0,0.011,0.022): pass
clapx=np.zeros(cn+2000); 
for o in (0,450,900): clapx[o:o+cn]+=clap*(0.6 if o else 1)
hn=int(0.05*SR); hat=hp(rng.normal(0,1,hn),7000)*env(hn,0.0005,0.012)
on=int(0.22*SR); ohat=hp(rng.normal(0,1,on),6500)*env(on,0.001,0.07)
side=np.ones(N)
beats=np.arange(DROP,END,B)
for i,bt in enumerate(beats):
    add(kick,bt,0.95,d=True)
    s0=int(bt*SR); ln=int(0.32*SR); dk=1-0.75*np.exp(-np.arange(ln)/SR/0.09); side[s0:s0+ln]=np.minimum(side[s0:s0+ln],dk[:N-s0][:ln] if s0+ln>N else dk)
    if i%2==1: add(clapx,bt,0.28,0.3,d=True)
    add(ohat,bt+B/2,0.06,0.08,d=True)
    for k in (1,3): add(hat,bt+k*B/4,0.035*(0.7+0.3*rng.random()),0.03,d=True)
# fill antes del drop
for k in range(4): add(clapx,DROP-B+k*B/4,0.08+0.05*k,d=True)
# --- armonía: Fmaj7 | G6 | Em7 | Am7 (en C mayor, luminoso)
prog=[[53,57,60,64],[55,59,62,64],[52,55,59,62],[57,60,64,67]]
roots=[41,43,40,45]
bar=4*B
def chord_at(t): return int(((t)//bar)%4)
# pad intro (filtro que abre) + pad suave todo el tema
def pad(notes,n,cut):
    x=sum(saw(midi(m),n,d) for m in notes for d in (-0.004,0.004))/8
    return x
t0=0.0
while t0<DROP:
    n=int(bar*SR); c=prog[chord_at(t0+bar*2)]  # empezar en Em7->Am7 rumbo al drop
    x=pad(c,n,0); 
    cut=np.linspace(400,2500,n) if True else None
    y=np.zeros(n); blk=2048
    for j in range(0,n,blk):
        fc=400+2400*((t0+j/SR)/DROP)**2; y[j:j+blk]=lp(x[j:j+blk],min(fc,8000))
    add(y*env(n,0.3,9)*0.35,t0,0.9,1.0); t0+=bar
# riser de ruido
rn=int(DROP*SR); rise=hp(rng.normal(0,1,rn),2000)*np.linspace(0,1,rn)**3*0.035; add(rise,0)
# stabs de acordes (house) en contratiempos
st=int(0.18*SR)
for bt in np.arange(DROP,END,B/2):
    pos=round((bt-DROP)/(B/2))
    if pos%8 in (1,3,6):  # síncopa
        c=prog[chord_at(bt-DROP)]
        x=sum(saw(midi(m+12),st,d) for m in c for d in (-0.006,0.0,0.006))/12
        x=lp(x,3200)*env(st,0.002,0.07)
        add(x*1.0,bt,0.8,1.0)
# pad de fondo bajo el groove
for k,bt in enumerate(np.arange(DROP,END,bar)):
    n=int(bar*SR); c=prog[chord_at(bt-DROP)]
    add(lp(pad(c,n,0),1200)*env(n,0.05,6)*0.18,bt,1.0,0.9)
# --- bajo funky (16avos con octavas)
pat=[1,0,0,1, 0,0,1,0, 1,0,1,0, 0,1,0,1]
oct_=[0,0,0,12,0,0,0,0,0,0,12,0,0,7,0,12]
bn=int(B/4*SR*0.9)
for bt in np.arange(DROP,END,B/4):
    s=round((bt-DROP)/(B/4))%16
    if pat[s]:
        m=roots[chord_at(bt-DROP)]+oct_[s]-12
        x=saw(midi(m),bn)*0.6+np.sin(2*np.pi*midi(m)*np.arange(bn)/SR)*0.8
        e=env(bn,0.002,0.09); x=lp(x*e,600+900*e.mean())
        add(np.tanh(x*1.5)*0.75,bt)
# --- arpegio brillante desde el paso 2 (5.5s)
an=int(B/4*SR)
for bt in np.arange(5.5,END,B/4):
    s=round((bt-5.5)/(B/4))
    c=prog[chord_at(bt-DROP)]; m=c[[0,1,2,3,2,1][s%6]]+24
    x=(saw(midi(m),an)*0.3+np.sin(2*np.pi*midi(m)*np.arange(an)/SR))*env(an,0.002,0.05)
    pan=0.5+0.4*np.sin(s*0.7)
    add(lp(x,5000)*0.10,bt,1-pan*0.6,0.4+pan*0.6)
# acorde final que suena hasta el cierre
n=int((DUR-END)*SR); c=prog[3]
fin=lp(pad(c+[c[0]+12],n,0),2500)*env(n,0.01,0.6)*0.5; add(fin,END); add(kick*0.9,END,d=True); add(clapx*0.4,END,d=True)
# sidechain sobre lo que no es batería: aproximación -> aplicar a todo y sumar batería limpia sería mejor; simple:
L*=side; R*=side; L+=DL; R+=DR
# master
mix=np.stack([L,R],1); mix=hp(mix.T,30).T
mix/= np.max(np.abs(mix))+1e-9; mix=np.tanh(mix*1.8)/np.tanh(1.8)
fade=int(0.4*SR); mix[-fade:]*=np.linspace(1,0,fade)[:,None]
wf.write("/tmp/musica/tema.wav",SR,(mix*0.89*32767).astype(np.int16))
print("ok")
