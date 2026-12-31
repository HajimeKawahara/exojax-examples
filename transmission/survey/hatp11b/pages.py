"""A4 plots and tables for the Japanese experiment report."""
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

from contrast import operators, push
from likelihood import measure
from trial import WORK

W,H,L,R = 595.,842.,42.,553.
INK,BLUE,RED,MUTED = "#152e40","#007583","#bf571c","#526977"
PALE,GRID,LIGHT = "#e6f4f3","#d2dfe2","#f2f6f7"
for weight in (400,700):
    fontManager.addfont(WORK/f"cache/JP{weight}.ttf")
FAMILIES = ["Noto Sans JP", "DejaVu Sans"]
JP = FontProperties(family=FAMILIES)
BOLD = FontProperties(family=FAMILIES,weight="bold")
mpl.rcParams.update({"font.family":FAMILIES,"font.size":8,"pdf.fonttype":42,
                     "axes.edgecolor":GRID,"axes.labelcolor":INK,"axes.linewidth":.6,
                     "xtick.color":MUTED,"ytick.color":MUTED,"text.color":INK,
                     "path.simplify":False,"xtick.major.width":.5,"ytick.major.width":.5})


def title(k):
    return "+".join(k)


class Book:
    def __init__(self,pdf):
        self.pdf,self.fig,self.number = pdf,None,0

    def box(self,x,y,w,h,color):
        self.fig.add_artist(Rectangle((x/W,(H-y-h)/H),w/W,h/H,
                            transform=self.fig.transFigure,facecolor=color,edgecolor="none",zorder=-1))

    def text(self,x,y,s,size=10,color=INK,bold=False,width=None,align="left"):
        p = self.fig.text(x/W,1.-y/H,str(s),fontproperties=BOLD if bold else JP,fontsize=size,
                          ha=align,va="top",color=color,linespacing=1.42)
        if width is None:
            width = R-x if align=="left" else x-L
        actual = p.get_window_extent(self.fig.canvas.get_renderer()).width
        if actual>width:
            scale = width/actual
            if scale<.86:
                print("Tight text",self.number,round(size*scale,1),str(s)[:54])
            p.set_fontsize(size*scale)

    def paragraph(self,y,lines,size=10,color=INK,step=18):
        for j,line in enumerate(lines):
            self.text(L,y+j*step,line,size,color)

    def heading(self,y,label):
        self.box(L,y+3,3.5,12,BLUE)
        self.text(L+10,y,label,11.3,INK,True)

    def start(self,section,heading,subtitle):
        self.close()
        self.number += 1
        self.fig=plt.figure(figsize=(W/72,H/72),dpi=72)
        self.box(L,26,27,2.5,RED)
        self.box(L+27,26,R-L-27,2.5,BLUE)
        self.text(L,35,"JWST   /   TRANSMISSION SURVEY     ·     HAT-P-11 b",8.2,BLUE,True)
        self.text(R,35,section,8.5,MUTED,True,align="right")
        self.text(L,54,heading,21,INK,True)
        self.text(L,91,subtitle,9.5,MUTED)
        return self

    def close(self):
        if self.fig is not None:
            self.box(L,798,R-L,.7,GRID)
            self.text(L,804,"HAT-P-11 b     /     G395H  ·  SOSS  ·  LRS      /      MCEG  0.5.0",7.7,MUTED)
            self.text(R,802,f"{self.number:02}",10,BLUE,True,align="right")
            self.pdf.savefig(self.fig,dpi=200)
            plt.close(self.fig)
            self.fig=None

    def table(self,y,widths,labels,rows,h=23,size=9.1,high=()):
        widths = np.array(widths,dtype=float)
        widths *= (R-L)/sum(widths)
        for j,row in enumerate([labels,*rows]):
            top = y+j*h
            self.box(L,top,R-L,h,INK if j==0 else PALE if j-1 in high else LIGHT if j%2 else "white")
            offset = L
            for k,(col,w) in enumerate(zip(row,widths,strict=True)):
                bold=j==0 or k==0 or j-1 in high
                fg="white" if j==0 else BLUE if j-1 in high else INK
                tx = offset+5 if not k else offset+w-5
                self.text(tx,top+.5*(h-size*1.4),col,size,fg,bold,w-9,"left" if not k else "right")
                offset+=w
        bottom=y+(len(rows)+1)*h
        self.box(L,bottom,R-L,.7,GRID)
        return bottom

    def axes(self,y,h,ylabel,xlabel="",x=94,w=454):
        ax=self.fig.add_axes([x/W,(H-y-h)/H,w/W,h/H])
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=GRID,linewidth=.45)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(axis="both",length=2.8,pad=3,labelsize=8.2)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
        ax.set_ylabel(ylabel,size=8.8,labelpad=6)
        if xlabel:
            ax.set_xlabel(xlabel,size=8.7,labelpad=4)
        return ax


def line(ax,x,q,color,cuts,alpha=.21,width=1.1):
    for i in np.split(np.arange(len(x)),cuts):
        ax.fill_between(x[i],q[0,i],q[2,i],color=color,alpha=alpha,lw=0.)
        ax.plot(x[i],q[1,i],color=color,lw=width)


def observed(ax,x,y,sigma,native):
    ax.errorbar(x,y,yerr=sigma,fmt=".",ms=1.35 if native else 3.1,
                color=INK,ecolor="#8b9ea9" if native else "#849bac",
                alpha=.52 if native else .85,elinewidth=.32 if native else .65,
                capsize=0,zorder=1)


def measurement(book,bands,detail,b,k,other,mode,det=None):
    d = measure(b)
    r = dict(G=300,S=150,M=55)[b]
    a,_ = operators(d,r)
    native = mode=="native"
    if native:
        keep = d["det"]==det
        x,y,sigma = d["wave"][keep],d["y"][keep],np.sqrt(d["covariance"].diagonal()[keep])
        cuts = np.flatnonzero(abs(np.diff(d["pixel"][keep]))!=1)+1
        label = "G1    NIRSpec G395H  ·  NRS"+str(det)
        sub = f"推定回の全{len(x):,}列。黒点・較正を含む N+S のモデルを列ごとに比較。"
        note = ("B+S の列予測は、ビン平均で推定した事後分布を元の列へ投影したもの。"
                if det==1 else "長波長端で列ごとの誤差が大きい。残差の縦軸は観測値から N+S の中央値を引いた深さ。")
    else:
        x=a @ d["wave"]
        y,c = push(a,d["y"],d["covariance"])
        sigma=np.sqrt(c.diagonal())
        keep=slice(None)
        cuts=np.flatnonzero(np.diff(x)>.08)+1 if b=="G" else []
        label=dict(G="G1    G395H  ·  R = 300", S="S    NIRISS SOSS  ·  R = 150",
                   M="M    MIRI LRS  ·  R = 55")[b]
        sub=dict(G="同じ列を集約した165点。G1 単独で推定した B と N を同じビン上で比較。",
                 S="後日の補助観測。CLEAR の1次だけを使い、両方の広帯域解析に同じ176点を入れた。",
                 M="追加解析。LRS の46点を両方の広帯域解析に加えた。主指標の判定から独立。")[b]
        note=dict(G="誤差は全共分散をビン変換し、対角成分の平方根を表示。N の予測も標本ごとにビン変換した。",
                  S="ATOCA の精度警告がある。1.0–2.4 µm だけを使う条件でも分子別の変化を調べた。",
                  M="列別の誤差に300 ppmを二乗和で加えた。恒星の5.4 µm以長は黒体で外挿しており、解釈は限定的。")[b]
    def model(arm):
        return bands[f"{b}_{arm}_{mode}"][:,keep]
    primary,alt=model(k),model(other)
    color = BLUE if k.startswith("N") else RED
    second= RED if color==BLUE else BLUE
    book.start("推定に使用した観測",label,sub)
    book.heading(121,"観測値 ±1σ と "+title(k)+" のモデル")
    main=book.axes(150,185,"通過深さ  (ppm)")
    observed(main,x,y,sigma,native)
    line(main,x,primary,color,cuts,.32,1.15)
    book.heading(375,"モデルの拡大図")
    book.text(210,376,title(k)+"   中央値と90%信用帯",9,color,True,155)
    book.text(382,376,title(other)+"   中央値と90%信用帯",9,second,True,170)
    mini=book.axes(400,124,"通過深さ  (ppm)")
    line(mini,x,alt,second,cuts,.17,.85)
    line(mini,x,primary,color,cuts,.2,.95)
    book.heading(560,"残差   観測値 − "+title(k)+" のモデル中央値")
    res=book.axes(586,112,"残差  (ppm)","波長  (µm)")
    observed(res,x,y-primary[1],sigma,native)
    res.axhline(0.,color=color,lw=1.)
    for ax in (main,mini,res):
        edge=.007*np.ptp(x)
        ax.set_xlim(x[0]-edge,x[-1]+edge)
    stat=detail["residuals"][b+"_"+k+("_native" if native else "")]
    book.paragraph(744,[note,
        f"誤差棒の中央値は{np.median(sigma):.0f} ppm。点ごとの帯は4,096標本の5–95%点で、測定ノイズは含まない。",
        f"共分散で白色化した残差のRMSは{stat['rms']:.3f}（{stat['n']:,}点）。同じデータへの当てはまりを表す。"
        if not native else f"両検出器を合わせた3,201列で、共分散を用いて白色化した残差のRMSは{stat['rms']:.3f}。"],
        size=8.7,color=MUTED,step=15)


def forecast(book,bands,detail):
    d=measure("G")
    x=d["wave"]
    cuts=np.flatnonzero((np.diff(d["det"])!=0)|(abs(np.diff(d["pixel"]))!=1))+1
    book.start("事前予測   /   G2","別日の予測分布","G1 の設計を使い、別の日の黒点被覆率と較正誤差を新たに積分した。図は全て開封前の予測。")
    book.heading(120,"N+S が予測する列別の通過深さ")
    ax=book.axes(148,144,"深さ  (ppm)","波長  (µm)")
    line(ax,x,bands["noisy_NS"],"#97a4b1",cuts,.34,.55)
    line(ax,x,bands["forecast_NS"],BLUE,cuts,.32,1.)
    ax.set_xlim(x[0],x[-1])
    book.text(L,335,"緑はモデルの5–95%信用帯。灰色は測定ノイズも含む5–95%予測区間。",9.4)
    book.heading(366,"採点するビン内構造   H y   のモデル")
    m=bands["detail_NS"].shape[1]
    v=np.arange(1,m+1)
    middle=book.axes(392,116,"構造  (ppm)")
    line(middle,v,bands["detail_BS"],RED,[],.22,.65)
    line(middle,v,bands["detail_NS"],BLUE,[],.23,.65)
    book.text(95,534,"N+S   中央値と90%信用帯",9,BLUE,True,194)
    book.text(310,534,"B+S   中央値と90%信用帯",9,RED,True)
    book.heading(565,"同じ構造の予測区間   N+S、測定ノイズ込み")
    bottom=book.axes(590,106,"構造  (ppm)","Helmert コントラスト番号（検出器、ビン、列の順）")
    line(bottom,v,bands["noisy_detail_NS"],"#718799",[],.38,.6)
    for a in (middle,bottom):
        a.set_xlim(1,m)
    amp=detail["signal"]["NS"]["rms"]
    book.paragraph(744,[
        f"ビン内構造のモデルRMSは中央値{amp[1]:.1f} ppm（90%範囲{amp[0]:.1f}–{amp[2]:.1f} ppm）。",
        f"対して、コントラスト1成分の測定誤差は中央値{detail['median_noise_ppm']:.0f} ppm。中段と下段で縦軸が異なる。",
        "各ビン内で一定のオフセットは消える。採点には全3,036成分の共分散を用い、平均値は使わない。"],
        8.8,MUTED,15)
