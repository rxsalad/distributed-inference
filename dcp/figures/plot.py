import csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":["PingFang HK","Arial Unicode MS"],"axes.unicode_minus":False,
 "font.size":10,"axes.edgecolor":"#cccccc","axes.labelcolor":"#666666","xtick.color":"#666666","ytick.color":"#666666",
 "axes.spines.top":False,"axes.spines.right":False,"axes.titlecolor":"#191919","axes.titlesize":11,"axes.titleweight":"bold",
 "axes.titlelocation":"left","figure.dpi":100,"savefig.dpi":160})
S=["tp8","dcp","dpa"]; N={"tp8":"TP8","dcp":"DCP","dpa":"DPA"}; C={"tp8":"#257de0","dcp":"#f47230","dpa":"#00b894"}
TX="#191919"
def load(s,sc): return list(csv.DictReader(open(f"csv/{s}_{sc}.csv")))
def legend(fig,y=0.995):
    hs=[plt.Rectangle((0,0),1,1,color=C[s]) for s in S]
    fig.legend(hs,[N[s] for s in S],loc="upper right",ncol=3,frameon=False,bbox_to_anchor=(0.99,y),labelcolor=TX)
def grid(ax,axis="y"): ax.grid(axis=axis,color="#ebebeb",lw=0.8); ax.set_axisbelow(True)

# 1 KV pool
fig,ax=plt.subplots(figsize=(7,2.6))
vals={"tp8":2.306496,"dcp":18.276864,"dpa":1.583744*8}
for i,s in enumerate(S):
    ax.barh(i,vals[s],color=C[s],height=0.5)
    ax.text(vals[s]+0.3,i,f"{vals[s]:.2f}M tokens ({vals[s]/vals['tp8']:.2f}×)",va="center",color=TX)
ax.set_yticks(range(3),[N[s] for s in S]); ax.invert_yaxis(); ax.set_xlim(0,24); ax.set_xlabel("Total KV cache capacity per node (million tokens)"); grid(ax,"x")
ax.set_title("KV cache capacity: DCP 7.92×, DPA 5.49×\n(replicated attention weights use memory)"); fig.tight_layout(); fig.savefig("figures/fig1_kv_capacity.png"); plt.close()

# 2 throughput
sc=[("chat","chat 1K/512"),("doc","doc 32K/512"),("long","long 100K/1K"),("gen","gen 1K/4K")]
fig,axs=plt.subplots(1,4,figsize=(14,3.8))
for ax,(k,t) in zip(axs,sc):
    d={s:load(s,k) for s in S}; pts=[r["point"] for r in d["tp8"]]; w=0.26
    for j,s in enumerate(S):
        v=[float(r["output_tok_s"]) for r in d[s]]
        xs=[i+(j-1)*w for i in range(len(pts))]
        ax.bar(xs,v,width=w-0.03,color=C[s])
        ax.text(xs[-1],v[-1],f"{v[-1]:,.0f}",ha="center",va="bottom",fontsize=8,color=TX,rotation=90)
    ax.set_xticks(range(len(pts)),[f"c={p}" for p in pts]); ax.set_title(t); grid(ax)
    ax.set_ylim(0,ax.get_ylim()[1]*1.12)
axs[0].set_ylabel("Output throughput (tok/s)")
fig.suptitle("Output throughput: DPA leads at short context + high concurrency; DCP leads at long context",x=0.01,ha="left",fontweight="bold",fontsize=12)
legend(fig); fig.tight_layout(rect=(0,0,1,0.93)); fig.savefig("figures/fig2_throughput.png"); plt.close()

# 3 single request
L=[1,32,100]; lab=["1K","32K","100K"]
ttft={"tp8":[0.05,0.96,4.50],"dcp":[0.05,0.96,4.54],"dpa":[0.12,3.2,22.1]}
tpot={"tp8":[7.1,8.0,9.1],"dcp":[11.0,11.1,11.2],"dpa":[10.1,11.2,12.1]}
fig,axs=plt.subplots(1,2,figsize=(10,3.6))
for ax,dat,t,yl,fmt in [(axs[0],ttft,"TTFT (time to first token)","seconds","{:.1f}"),(axs[1],tpot,"TPOT (time per output token)","ms","{:.1f}")]:
    for s in S:
        ax.plot(L,dat[s],color=C[s],lw=2,marker="o",ms=7,mec="white",mew=1.5)
    def T(x,y,t,**k): ax.text(x,y,t,fontsize=8.5,color=TX,**k)
    if dat is ttft:
        T(32,3.2+1.2,"3.2",ha="center",va="bottom")
        T(103,22.1,"22.1",ha="left",va="center"); T(103,4.5,"4.5 (TP8≈DCP)",ha="left",va="center")
    else:
        T(32,8.0-0.5,"8.0",ha="center",va="top"); T(32,11.2+0.6,"11.1 / 11.2",ha="center",va="bottom")
        T(103,12.1,"12.1",ha="left",va="center"); T(103,11.2-0.1,"11.2",ha="left",va="center"); T(103,9.1,"9.1",ha="left",va="center")
    ax.set_xticks(L,lab); ax.set_xlim(-3,150); ax.set_title(t); ax.set_ylabel(yl); ax.set_xlabel("Input length (to scale)"); grid(ax)
axs[0].set_ylim(0,25); axs[1].set_ylim(0,14)
fig.suptitle("Single-request latency (c=1): DCP matches TP8 on TTFT but decodes ~20–55% slower",x=0.01,ha="left",fontweight="bold",fontsize=12)
legend(fig); fig.tight_layout(rect=(0,0,1,0.92)); fig.savefig("figures/fig3_single.png"); plt.close()

# 4 saturation tail: doc c96, long c48
pts=[("doc","96","doc 32K\nc=96"),("doc","384","doc 32K\nc=384"),("long","48","long 100K\nc=48"),("long","128","long 100K\nc=128"),("long","192","long 100K\nc=192")]
metrics=[("ttft_p50_s","TTFT p50 (s)","{:.1f}"),("itl_p99_ms","ITL p99 (ms)","{:,.0f}"),("kv_mean_peak","Peak KV usage (mean)","{:.0%}")]
fig,axs=plt.subplots(1,3,figsize=(17,3.9))
for ax,(m,t,f) in zip(axs,metrics):
    for gi,(k,p,_) in enumerate(pts):
        for j,s in enumerate(S):
            r=[x for x in load(s,k) if x["point"]==p][0]; v=float(r[m])
            x=gi+(j-1)*0.26; ax.bar(x,v,width=0.23,color=C[s]); ax.text(x,v,f.format(v),ha="center",va="bottom",fontsize=7.5,color=TX,rotation=90 if m!="kv_mean_peak" else 0)
    ax.set_xticks(range(len(pts)),[p[2] for p in pts],fontsize=8.5); ax.set_title(t); grid(ax)
    ax.set_ylim(0,ax.get_ylim()[1]*1.15)
axs[2].set_yticks([0,.25,.5,.75,1],["0","25%","50%","75%","100%"])
fig.suptitle("Long context, high concurrency (incl. saturation points): TP8 queues longest, DCP stays lowest until ~93% KV, DPA has the worst ITL tail",x=0.01,ha="left",fontweight="bold",fontsize=12)
legend(fig); fig.tight_layout(rect=(0,0,1,0.91)); fig.savefig("figures/fig4_saturation.png"); plt.close()

# ---------- extra figures ----------
def get(s,k,p): return [x for x in load(s,k) if x["point"]==str(p)][0]
NAME={"chat":"chat 1K/512","doc":"doc 32K/512","long":"long 100K/1K","gen":"gen 1K/4K"}
def pointchart(fname,pts,metric,title,ylabel,log=False,p99=None,fmt="{:,.1f}",w=11,h=3.8):
    fig,ax=plt.subplots(figsize=(w,h)); n=len(pts)
    for i,(k,p) in enumerate(pts):
        for j,s in enumerate(S):
            r=get(s,k,p); v=float(r[metric]); x=i+(j-1)*0.27
            ax.bar(x,v,width=0.25,color=C[s])
            if p99:
                ax.plot([x],[float(r[p99])],marker="_",ms=14,mew=2,color=TX,ls="none")
    ax.set_xticks(range(n),[f"{NAME[k]}\nc={p}" for k,p in pts]); grid(ax); ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log"); ax.set_yticks([1,3,10,30,100,300,1000],["1","3","10","30","100","300","1000"]); ax.minorticks_off()
    ax.set_title(title)
    hs=[plt.Rectangle((0,0),1,1,color=C[s]) for s in S]; lb=[N[s] for s in S]
    if p99:
        hs.append(plt.Line2D([],[],marker="_",ms=12,mew=2,color=TX,ls="none")); lb.append("p99")
    fig.legend(hs,lb,loc="upper right",ncol=4,frameon=False,bbox_to_anchor=(0.99,0.995),labelcolor=TX)
    fig.tight_layout(rect=(0,0,1,0.92)); fig.savefig(f"figures/{fname}"); plt.close()

P_TTFT=[("chat",256),("chat",1024),("doc",8),("doc",32),("doc",96),("doc",384),("doc",576),("long",2),("long",16),("long",48),("long",128),("long",192),("gen",1024)]
pointchart("fig6_ttft.png",P_TTFT,"ttft_p50_s","TTFT: bar = p50, black tick = p99 (log axis).\nTP8 queues longest under pressure; DPA is slow even at low concurrency","seconds",log=True,p99="ttft_p99_s",w=15)
P_TPOT=[("chat",16),("chat",1024),("doc",32),("doc",96),("doc",384),("long",16),("long",48),("long",128),("long",192),("gen",256),("gen",1024)]
pointchart("fig7_tpot.png",P_TPOT,"tpot_p50_ms","TPOT: bar = p50, black tick = p99.\nDCP is usually above TP8; DPA is lower at high-concurrency short context","ms",p99="tpot_p99_ms",w=13)
P_ITL=[("chat",1024),("doc",32),("doc",96),("doc",384),("long",16),("long",48),("long",128),("long",192),("gen",1024)]
pointchart("fig8_itl.png",P_ITL,"itl_p99_ms","ITL p99: DPA stalls reach seconds in scenarios with long prefills","ms",w=13)

# KV peak: five original saturation points + extra points
P_KV=[("chat",1024),("doc",32),("doc",96),("doc",384),("long",16),("long",48),("long",128),("long",192),("gen",1024)]
fig,ax=plt.subplots(figsize=(13,3.8))
for i,(k,p) in enumerate(P_KV):
    for j,s in enumerate(S):
        r=get(s,k,p); v=float(r["kv_mean_peak"]); x=i+(j-1)*0.27
        ax.bar(x,v,width=0.25,color=C[s]); ax.text(x,v+0.02,f"{v:.0%}" if v>=0.1 else f"{v:.1%}",ha="center",fontsize=8,color=TX)
        if s=="dpa": ax.plot([x],[float(r["kv_max_peak"])],marker="_",ms=14,mew=2,color=TX,ls="none")
ax.set_xticks(range(len(P_KV)),[f"{NAME[k]}\nc={p}" for k,p in P_KV]); ax.set_yticks([0,.25,.5,.75,1],["0","25%","50%","75%","100%"]); ax.set_ylim(0,1.15); grid(ax)
ax.set_title("Peak KV usage: bar = mean across engines; black tick = busiest DPA rank.\nTP8 is full from doc c=96; DCP reaches 93% only at long c=192; DPA's busiest rank is full at doc c=384 and long c=128/192")
hs=[plt.Rectangle((0,0),1,1,color=C[s]) for s in S]+[plt.Line2D([],[],marker="_",ms=12,mew=2,color=TX,ls="none")]
fig.legend(hs,["TP8","DCP","DPA","DPA busiest rank"],loc="upper right",ncol=4,frameon=False,bbox_to_anchor=(0.99,0.995),labelcolor=TX)
fig.tight_layout(rect=(0,0,1,0.92)); fig.savefig("figures/fig9_kv_peak.png"); plt.close()

# relative throughput vs TP8
pts=[("chat",16),("chat",256),("chat",1024),("doc",8),("doc",32),("doc",96),("doc",384),("doc",576),("long",2),("long",16),("long",48),("long",128),("long",192),("gen",64),("gen",256),("gen",512),("gen",1024)]
fig,ax=plt.subplots(figsize=(15,3.8)); ax.axhline(0,color="#999999",lw=1)
for i,(k,p) in enumerate(pts):
    b=float(get("tp8",k,p)["output_tok_s"])
    for j,s in enumerate(["dcp","dpa"]):
        d=(float(get(s,k,p)["output_tok_s"])/b-1)*100; x=i+(j-.5)*0.3
        ax.bar(x,d,width=0.28,color=C[s]); ax.text(x,d+(2 if d>=0 else -2),f"{d:+.0f}%",ha="center",va="bottom" if d>=0 else "top",fontsize=8,color=TX)
ax.set_xticks(range(len(pts)),[f"{NAME[k]}\nc={p}" for k,p in pts],fontsize=8.5); ax.set_ylim(-70,205); grid(ax); ax.set_ylabel("Throughput change vs TP8 (%)")
ax.set_title("Throughput vs TP8: DCP leads at long context + high concurrency,\nDPA at short context + high concurrency")
hs=[plt.Rectangle((0,0),1,1,color=C[s]) for s in ["dcp","dpa"]]
fig.legend(hs,["DCP","DPA"],loc="upper right",ncol=2,frameon=False,bbox_to_anchor=(0.99,0.995),labelcolor=TX)
fig.tight_layout(rect=(0,0,1,0.92)); fig.savefig("figures/fig5_relative.png"); plt.close()

# per-GPU memory (4.1)
fig,ax=plt.subplots(figsize=(10,3.4))
comp=[("Weights",{"tp8":79.74,"dcp":79.74,"dpa":96.09},"#666666"),
      ("Other non-torch",{"tp8":1.97,"dcp":3.10,"dpa":5.25},"#9c9c9c"),
      ("Activations (reserved)",{"tp8":7.2,"dcp":6.98,"dpa":25.62},"#c4c4c4"),
      ("CUDA graphs",{"tp8":5.84,"dcp":6.10,"dpa":14.82},"#e0e0e0")]
kvp={"tp8":150.95,"dcp":149.52,"dpa":103.65}
for i,s in enumerate(S):
    left=0
    for nm,d,col in comp:
        v=d[s]; ax.barh(i,v,left=left,color=col,height=0.55,edgecolor="white",linewidth=1.5)
        if v>=9: ax.text(left+v/2,i,f"{v:.1f}",ha="center",va="center",fontsize=8.5,color="white" if col in("#666666","#9c9c9c") else TX)
        left+=v
    ax.barh(i,kvp[s],left=left,color=C[s],height=0.55,edgecolor="white",linewidth=1.5)
    ax.text(left+kvp[s]/2,i,f"KV cache {kvp[s]:.1f}",ha="center",va="center",color="white",fontsize=9.5,fontweight="bold")
ax.axvline(246.27,color="#999999",lw=1,ls="--"); ax.text(246.27,-0.52,"budget 246.27 (0.92 × 267.69)",ha="right",va="bottom",fontsize=8.5,color="#666666")
ax.set_yticks(range(3),[N[s] for s in S]); ax.invert_yaxis(); ax.set_xlim(0,252); ax.set_ylim(2.5,-0.75); ax.set_xlabel("Per-GPU memory (GiB)"); grid(ax,"x")
ax.set_title("Per-GPU memory budget: DPA spends far more on weights, activations and CUDA graphs, leaving less for KV")
hs=[plt.Rectangle((0,0),1,1,color=c) for _,_,c in comp]+[plt.Rectangle((0,0),1,1,color="#257de0")]
fig.legend(hs,[n for n,_,_ in comp]+["KV cache (scheme color)"],loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(0.5,0.0),labelcolor=TX,fontsize=9)
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig("figures/fig10_gpu_mem.png"); plt.close()

# 5.2 estimated end-to-end latency = TTFT p50 + TPOT p50 x output length (computed from csv)
E=[("doc",96,512),("doc",384,512),("long",48,1024),("long",128,1024),("long",192,1024)]
fig,ax=plt.subplots(figsize=(10,3.8)); D={}
for s_ in S:
    D[s_]=[float(get(s_,k,p)["ttft_p50_s"])+float(get(s_,k,p)["tpot_p50_ms"])/1000*o for k,p,o in E]
for i in range(len(E)):
    for j,s_ in enumerate(S):
        v=D[s_][i]; x=i+(j-1)*0.27; ax.bar(x,v,width=0.25,color=C[s_]); ax.text(x,v+14,f"{v:.0f}",ha="center",fontsize=8.5,color=TX)
ax.set_xticks(range(len(E)),[f"{NAME[k]}\nc={p} ({o} out)" for k,p,o in E]); ax.set_ylabel("seconds (TTFT p50 + TPOT p50 x output length)"); ax.set_ylim(0,1350); grid(ax)
ax.set_title("Estimated end-to-end latency (rough, p50 only): DCP is shortest at every point, by 12%-25% vs TP8")
legend(fig); fig.tight_layout(rect=(0,0,1,0.92)); fig.savefig("figures/fig11_e2e.png"); plt.close()
