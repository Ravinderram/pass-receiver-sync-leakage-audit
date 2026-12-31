"""Two new compact figures: timing errors against the human reference, and the test on another provider. Values come from Phase 5 tables."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from figures_base import *
P5=f"{REV}/phase_05_validation"
def errors():
    e=rd(f"{P5}/results/elastic/errors_per_pass.csv"); T=rd(f"{P5}/elastic_timestamp_validation.csv"); T=T[T.match_id=="mean of matches"]
    f,A=plt.subplots(1,2,figsize=(3.35,1.85)); k=np.arange(0,26)
    for s,n,c,m in (("databallpy","DataBallPy",R,"^"),("own","our synchroniser",B,"o"),("provider","provider time",INK,"s")):
        y=[100*(e["error_"+s].abs()<=i).groupby(e.match_id).mean().mean() for i in k]; A[0].plot(k*40,y,color=c,lw=1.2,marker=m,ms=2.6,markevery=[2,10,25],label=n)
    A[0].axvline(80,color=LIGHT,lw=.8,zorder=0); A[0].set(xlabel="Absolute error up to (ms)",ylabel="Passes (%)",ylim=(0,108),title="(a) Timing error"); [A[0].text(x,y,s,color=INK,size=6,ha="right") for x,y,s in ((1000,100,"DataBallPy"),(1000,76,"our synchroniser"),(1000,14,"provider time"))]
    for s,n,c,m in (("DataBallPy","DataBallPy",R,"^"),("Own synchroniser","our synchroniser",B,"o")):
        t=T[T.source==s].sort_values("offset_s"); A[1].plot(t.offset_s,100*t.window_ends_after_reference,color=c,lw=1.2,marker=m,ms=3,label=n)
    A[1].set(xlabel="Offset (s)",ylabel="Windows ending late (%)",ylim=(0,95),title="(b) Late windows",xticks=[0,.4,.8,1.2]); A[1].legend(loc="upper right",fontsize=6,handlelength=1.4,borderpad=0)
    for a in A: a.grid(axis="y",color="#ececec",lw=.5); a.set_axisbelow(True)
    f.subplots_adjust(.125,.2,.985,.89,wspace=.42); save(f,"fig_errors")
def external():
    x=rd(f"{P5}/external_model_performance.csv"); x=x[(x.reading=="mean of 70 models")&(x.anchor=="own")]; q=rd(f"{P4}/per_offset_results.csv")
    f,a=plt.subplots(figsize=(3.35,1.9)); g=lambda d,m:d[(d["model"] if "model" in d else d.method)==m].sort_values("offset_s")
    for m,n,c,k in (("R1","ball-free network",G,"s"),("nearest_teammate","nearest teammate",INK,None)):
        u,v=g(q,m),g(x,m); a.plot(u.offset_s,100*u.top1,color=c,lw=1.2,marker=k,ms=3.2,label=f"{n}, seven German matches"); a.plot(v.offset_s,100*v.top1,color=c,lw=1.2,ls="--",marker=k,ms=3.2,mfc="white",label=f"{n}, three Metrica matches")
        a.fill_between(v.offset_s,100*v.top1_lowest_match,100*v.top1_highest_match,color=c,alpha=.12,lw=0)
    a.set(xlabel="Offset of the window end before our emitted frame (s)",ylabel="Top-1 accuracy (%)",ylim=(15,95),xticks=OFF,yticks=range(20,81,20)); a.grid(axis="y",color="#ececec",lw=.5); a.set_axisbelow(True); a.legend(loc="upper right",fontsize=6,labelspacing=.25,borderpad=0)
    f.subplots_adjust(.12,.18,.985,.97); save(f,"fig_external")
if __name__=="__main__": errors(); external()
