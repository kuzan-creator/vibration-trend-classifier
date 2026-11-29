# Vibration trend classifier: log-domain values, floor removal via the
# largest low-value gap, then a binned change-point scan (spike/step/rise)
# to classify the trend and estimate the onset time.
import json,os
from statistics import median as M
from math import log10 as G,sqrt as W
T=.07
def S(t,v):
 y=[G(x) for x in v];n0=len(y);s=sorted(y);c=None;g=[]
 for i in range(n0-1):
  d=s[i+1]-s[i]
  if d>.3 and s[i]<G(.2):g.append((d,i))
 g.sort(reverse=True)
 if g:c=s[g[0][1]]
 if c is not None:
  k=[i for i in range(n0) if y[i]>c]
  if k:t=[t[i] for i in k];y=[y[i] for i in k]
 n=len(y)
 if n<15 or t[-1]-t[0]<14:return'insufficient_data',None
 b=max(1,n//120);u=[];m=[];C=[0]
 for s in range(0,n,b):
  e=min(n,s+b);u.append(M(t[s:e]));m.append(M(y[s:e]));C.append(C[-1]+e-s)
 B=len(m);d=sorted(abs(m[i+1]-m[i]) for i in range(B-1));sg=1.4826*d[len(d)//2]/1.41421356 if d else 0
 def V(j):return C[j]>=6 and C[B]-C[j]>=7 and u[j-1]-u[0]>=10 and u[-1]-u[j]>=14
 p=None;pe=0
 for j in range(1,B-2):
  if C[j]<6 or C[B]-C[j]<7 or u[-1]-u[j]<14:continue
  r=M(m[:j])
  for k in range(j+1,B):
   if C[B]-C[k]<3:continue
   z=m[j:k]
   if C[k]-C[j]<4 or u[k-1]-u[j]<2:continue
   w=M(z);e=w-r
   if e<T or e<=pe:continue
   if M(m[k:])-r>=.5*e:continue
   h=len(z)//3
   if h and(M(z[:h])<r+.7*e or M(z[h:2*h])<r+.7*e or M(z[2*h:])<r+.7*e):continue
   h=len(z)//2
   if h and M(z[h:])<M(z[:h])-.06:continue
   p,pe=j,e
 if p is not None:
  o=t[C[p]]
  if n-C[p]<=5 and t[-1]-o<7:return'insufficient_data',None
  return'spike_recovery',o
 J=-1;D=0
 for j in range(1,B):
  if not V(j):continue
  d=M(m[j:])-M(m[:j])
  if d>D:D,J=d,j
 if J>0 and D>=T:
  se=sg*W(1/C[J]+1/(C[B]-C[J])) if sg>0 else 0
  if D>=3*se:
   s1,L=A(u,m,C,B);x=L if L>0 else J;r=M(m[:x]);P=m[x:];w=max(1,len(P)//3)
   if M(P[:w])-r>=T and M(P[-w:])-r<.5*(M(P[:w])-r):return'spike_recovery',t[C[x]]
   s2,K,sl,R2=F(u,m,C,B)
   if s2 is not None and s2<.7*s1 and R2>=.08:
    o=R(t,y);return'sustained_rise',o if o is not None else u[K]
   pm=M(P);th=r+.3*(pm-r);sm=[M(y[max(0,i-2):min(n,i+3)]) for i in range(n)];k=max(0,C[x]-2)
   while k<min(n,C[x]+10) and sm[k]<th:k+=1
   if k>=min(n,C[x]+10):return'step_stable',u[x]
   o=t[min(k,n-1)]
   if n-1-k<=5 and t[-1]-o<7:return'insufficient_data',None
   return'step_stable',o
 for k in range(max(6,n-5),n-1):
  P=y[k:]
  if not 2<=len(P)<=5:continue
  r=M(y[:k])
  if M(P)-r>=T and min(P)-r>=T/2 and t[-1]-(t[k-1]+t[k])/2<7:return'insufficient_data',None
 return'no_change',None
def A(u,m,C,B):
 S=[0.];Q=[0.]
 for x in m:S.append(S[-1]+x);Q.append(Q[-1]+x*x)
 b=None
 for j in range(1,B):
  if not(C[j]>=6 and C[B]-C[j]>=7 and u[j-1]-u[0]>=10 and u[-1]-u[j]>=14):continue
  a=Q[j]-S[j]*S[j]/j;c=(Q[B]-Q[j])-(S[B]-S[j])**2/(B-j);s=a+c
  if b is None or s<b[0]:b=(s,j)
 return b if b else(float('inf'),-1)
def F(u,m,C,B):
 S=[0.];Q=[0.];P=[0.];E=[0.];N=[0.]
 for x,y in zip(u,m):S.append(S[-1]+y);Q.append(Q[-1]+y*y);P.append(P[-1]+x);E.append(E[-1]+x*x);N.append(N[-1]+x*y)
 b=None
 for k in range(1,B):
  if not(C[k]>=6 and C[B]-C[k]>=7 and u[k-1]-u[0]>=10 and u[-1]-u[k]>=14):continue
  a=Q[k]-S[k]*S[k]/k;n=B-k;sx=P[B]-P[k];sy=S[B]-S[k];xx=E[B]-E[k];xy=N[B]-N[k];yy=Q[B]-Q[k];de=n*xx-sx*sx
  if de<=0:continue
  sl=(n*xy-sx*sy)/de
  if sl<=0:continue
  ic=(sy-sl*sx)/n;ls=yy-2*ic*sy-2*sl*xy+n*ic*ic+2*ic*sl*sx+sl*sl*xx;s=a+ls;r=sl*(u[-1]-u[k])
  if b is None or s<b[0]:b=(s,k,sl,r)
 return b if b else(None,-1,0.,0.)
def R(t,y):
 n=len(y);r=M(y[:max(6,min(20,n//4))]);h=r+.09;s=[M(y[max(0,i-2):min(n,i+3)]) for i in range(n)]
 for i in range(n-3):
  if s[i]>=h and s[i+1]>=h and s[i+2]>=h and s[i+3]>=h:
   L=[s[k] for k in range(i,n) if t[i]+10<=t[k]<=t[i]+28]
   if len(L)>=3:
    if M(L)>=h:return t[i]
    continue
   if M(s[i:min(n,i+10)])>=h:return t[i]
 return None
def main():
 a=os.environ.get('MAKEFUN_INPUT_DIR','/input');b=os.environ.get('MAKEFUN_OUTPUT_DIR','/output')
 for f in os.listdir(a):
  if f.endswith('.in'):
   d=json.load(open(os.path.join(a,f),encoding='utf-8'));l,o=S(d['timestamps'],d['values']);os.makedirs(b,exist_ok=True)
   open(os.path.join(b,f[:-3]+'.out'),'w',encoding='utf-8').write(json.dumps({'label':l,'onset_time':o})+'\n')
if __name__=='__main__':main()
