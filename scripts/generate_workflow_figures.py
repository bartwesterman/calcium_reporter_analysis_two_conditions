#!/usr/bin/env python3
"""Generate the six JPG workflow panels used in the README.

The traces are illustrative/synthetic and show the effect of each processing step.
They are not experimental measurements.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path("figures")
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(4)
t = np.linspace(0, 110, 221)

def gauss(x, mu, sigma, amp):
    return amp * np.exp(-0.5 * ((x-mu)/sigma)**2)

# Representative low-range trace used for baseline/z-score/display panels.
drift = 36.0 - 0.18*t
green_true = drift + gauss(t,31.5,2.2,6.5) + gauss(t,92.0,4.2,8.0) + 0.6*np.sin(t/14) + rng.normal(0,0.35,len(t))
baseline = drift + 0.25*np.sin(t/22)
residual = green_true - baseline
quiet = (t>=40)&(t<=80)
Aquiet = np.median(residual[quiet])
corr = residual - Aquiet
base = (t>=0)&(t<=20)
mad = np.median(np.abs(corr[base]-np.median(corr[base])))
sig = 1.4826*mad if mad>1e-8 else np.std(corr[base])
z = (corr-np.median(corr[base]))/sig
norm = (corr-corr.min())/(corr.max()-corr.min())
peak = (t>=25)&(t<=35)
deltaF = np.max(corr[peak]) - np.mean(corr[base])

# Representative high-range trace used for crosstalk panel.
red_bg = 100.0
red = red_bg + 60*np.sin(t/17) + gauss(t,31.0,2.0,980) + gauss(t,92.0,4.5,150) + rng.normal(0,12,len(t))
tumor_true_hi = 1040 - 7.0*t + gauss(t,31.5,2.2,300) + gauss(t,92.0,4.2,330) + rng.normal(0,12,len(t))
alpha = 0.16
tumor_raw = tumor_true_hi + alpha*(red-red_bg)
tumor_corr = tumor_raw - alpha*(red-red_bg)

def panel_base(title, filename, formula_lines, explanation, software, figsize=(10,6.74)):
    fig=plt.figure(figsize=figsize,dpi=100)
    fig.patch.set_facecolor("white")
    border=FancyBboxPatch((0.008,0.008),0.984,0.984,transform=fig.transFigure,
        boxstyle="round,pad=0.008,rounding_size=0.02",fill=False,edgecolor="#d0d0d0",linewidth=2)
    fig.add_artist(border)
    fig.text(0.055,0.93,title,fontsize=24,ha="left",va="top")
    y=0.80
    for line in formula_lines:
        fig.text(0.055,y,line,fontsize=20,ha="left",va="top")
        y-=0.075
    fig.text(0.04,0.14,explanation,fontsize=20,ha="left",va="top",wrap=True)
    box=FancyBboxPatch((0.04,0.035),0.92,0.07,transform=fig.transFigure,
        boxstyle="round,pad=0.01,rounding_size=0.012",facecolor="#f5f5f5",
        edgecolor="#d8dfdf",linewidth=1.5)
    fig.add_artist(box)
    fig.text(0.5,0.068,"Software: "+software,fontsize=20,ha="center",va="center")
    return fig

def stim_spans(ax):
    ax.axvspan(30,35,color="#dcecf4",alpha=0.55,zorder=0)
    ax.axvspan(90,100,color="#dcecf4",alpha=0.55,zorder=0)

# 1
fig=panel_base(
 "1. Red → green bleed-through correction","workflow_step_1.jpg",
 [r"$G_{\mathrm{corr}}(t,p)=G_{\mathrm{raw}}(t,p)-\alpha\,[R_{\mathrm{raw}}(t,p)-R_{\mathrm{background}}]$"],
 "Removes the red-neuron component that leaks into the green\ntumor channel.",
 "nd2 • Dask • NumPy", figsize=(12.6,8.47))
ax=fig.add_axes([0.27,0.31,0.52,0.34]); stim_spans(ax)
ax.plot(t,tumor_raw,lw=2.4,label="Tumor signal")
ax.plot(t,tumor_corr,lw=2.4,ls="--",label="Corrected tumor signal")
ax.plot(t,red,lw=2.0,label="Neural signal")
ax.set_xlim(0,110); ax.set_xlabel("Time (sec)",fontsize=14); ax.set_ylabel("Signal",fontsize=14)
ax.tick_params(labelsize=12); ax.legend(fontsize=10,loc="upper right"); ax.grid(alpha=.22)
fig.savefig(OUT/"workflow_step_1.jpg",dpi=100,pil_kwargs={"quality":92}); plt.close(fig)

# 2
fig=panel_base(
 "2. Guarded baseline estimation","workflow_step_2.jpg",
 [r"$B_i=\frac{1}{w}\sum_{j=i-k}^{i+k}F_j,\qquad w=2k+1$",
  r"$B(t)=B_L+(B_R-B_L)\frac{t-t_L}{t_R-t_L}$"],
 "Estimates the strong downward drift while protecting the\nelectrical and glutamate response windows.",
 "NumPy")
ax=fig.add_axes([0.25,0.34,0.52,0.34]); stim_spans(ax)
ax.plot(t,green_true,lw=2.2,label="Input after crosstalk correction")
ax.plot(t,baseline,lw=2.5,label="Estimated baseline B(t)")
ax.set_xlim(0,110); ax.set_ylim(15,39); ax.set_xlabel("Time (s)",fontsize=13); ax.set_ylabel("Signal",fontsize=13)
ax.tick_params(labelsize=11); ax.legend(fontsize=9,loc="upper right"); ax.grid(alpha=.22)
fig.savefig(OUT/"workflow_step_2.jpg",dpi=100,pil_kwargs={"quality":92}); plt.close(fig)

# 3
fig=panel_base(
 "3. Baseline subtraction + quiet anchoring","workflow_step_3.jpg",
 [r"$F_{\mathrm{corr}}(t)=F_{\mathrm{raw}}(t)-B(t)-A_{\mathrm{quiet}}$"],
 "Subtracts the estimated drift. This is the step that flattens the\n≈20–30° downward baseline.",
 "NumPy")
ax=fig.add_axes([0.25,0.34,0.52,0.34]); stim_spans(ax)
ax.plot(t,green_true,lw=2.0,alpha=.55,label="Drifting input")
ax.plot(t,corr,lw=2.5,label="Corrected trace")
ax.axhline(0,lw=1,color="black",alpha=.7)
ax.set_xlim(0,110); ax.set_xlabel("Time (s)",fontsize=13); ax.set_ylabel("Corrected",fontsize=13)
ax.tick_params(labelsize=11); ax.legend(fontsize=9,loc="upper right"); ax.grid(alpha=.22)
fig.savefig(OUT/"workflow_step_3.jpg",dpi=100,pil_kwargs={"quality":92}); plt.close(fig)

# 4
fig=panel_base(
 "4. Robust z-score","workflow_step_4.jpg",
 [r"$z(t)=\frac{F(t)-\mathrm{median}(F_{\mathrm{baseline}})}{1.4826\,\mathrm{MAD}(F_{\mathrm{baseline}})}$"],
 "Expresses each response in units of baseline noise; z ≥ 3\nmarks a strong candidate response.",
 "NumPy")
ax=fig.add_axes([0.27,0.34,0.52,0.34]); stim_spans(ax)
ax.plot(t,z,lw=2.4); ax.axhline(3,lw=1.6,ls="--")
ax.set_xlim(0,110); ax.set_xlabel("Time (s)",fontsize=13); ax.set_ylabel("z",fontsize=13)
ax.tick_params(labelsize=11); ax.grid(alpha=.22)
fig.savefig(OUT/"workflow_step_4.jpg",dpi=100,pil_kwargs={"quality":92}); plt.close(fig)

# 5
fig=panel_base(
 "5. Display normalization + ΔF classification","workflow_step_5.jpg",
 [r"$y_{\mathrm{norm}}(t)=\frac{y_{\mathrm{corr}}(t)-\min(y_{\mathrm{corr}})}{\max(y_{\mathrm{corr}})-\min(y_{\mathrm{corr}})}$",
  r"$\Delta F=F_{\mathrm{peak},25\!:\!35s}-\overline{F}_{0\!:\!20s},\qquad \mathrm{positive\ if}\ \Delta F\geq5$"],
 "Scales profile shape to 0–1 for display and applies the absolute\nΔF ≥ 5 response criterion.",
 "NumPy")
ax=fig.add_axes([0.27,0.34,0.52,0.34]); stim_spans(ax)
ax.plot(t,norm,lw=2.4); ax.set_xlim(0,110); ax.set_ylim(-.05,1.05)
ax.set_xlabel("Time (s)",fontsize=13); ax.set_ylabel("0–1",fontsize=13)
ax.tick_params(labelsize=11); ax.grid(alpha=.22)
fig.savefig(OUT/"workflow_step_5.jpg",dpi=100,pil_kwargs={"quality":92}); plt.close(fig)

# 6
profiles=[]
for i in range(6):
    rr=np.random.default_rng(100+i)
    d=34.5-0.16*t
    x=d + gauss(t,31.5+rr.normal(0,.35),2.1,6.2+rr.normal(0,.6)) + gauss(t,92+rr.normal(0,.5),4.0,8.0+rr.normal(0,.8)) + rr.normal(0,.45,len(t))
    b=d
    c=x-b
    n=(c-c.min())/(c.max()-c.min())
    profiles.append(n)
P=np.vstack(profiles); mean=P.mean(0); sem=P.std(0,ddof=1)/np.sqrt(P.shape[0])
fig=panel_base(
 "6. Cell-line average profile","workflow_step_6.jpg",
 [r"$\overline{F}(t)=\frac{1}{n(t)}\sum_{i=1}^{n(t)}F_i(t),\qquad SEM(t)=\frac{SD(t)}{\sqrt{n(t)}}$"],
 "Combines normalized individual profiles into a model-level\nmean trajectory with SEM.",
 "NumPy • Matplotlib")
ax=fig.add_axes([0.27,0.34,0.52,0.34]); stim_spans(ax)
for row in P: ax.plot(t,row,lw=.8,alpha=.35)
ax.fill_between(t,mean-sem,mean+sem,alpha=.18,label="± SEM")
ax.plot(t,mean,lw=3,label="Mean profile")
ax.set_xlim(0,110); ax.set_ylim(-.05,1.05); ax.set_xlabel("Time (s)",fontsize=13); ax.set_ylabel("Normalized",fontsize=13)
ax.tick_params(labelsize=11); ax.legend(fontsize=9,loc="upper right"); ax.grid(alpha=.22)
fig.savefig(OUT/"workflow_step_6.jpg",dpi=100,pil_kwargs={"quality":92}); plt.close(fig)

print("Generated six workflow JPGs in figures/")
