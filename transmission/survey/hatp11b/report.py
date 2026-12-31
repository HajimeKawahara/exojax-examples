"""Render the requested Japanese report from pinned numerical outputs."""
import sys

from pages import Book, measurement, forecast, INK, BLUE, RED, MUTED, L, R, PALE, LIGHT, title
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from trial import WORK, OUT, read, digest

GASES = ("H2O","CO2","CO","CH4","SO2")
LABELS = dict(radius="R₁ / R★",T="温度 (K)",cloud="雲頂 (log bar)",dT="黒点温度差 (K)",
              fG="被覆率 G1 (%)", fS="被覆率 S (%)", fM="被覆率 M (%)")


def interval(q,decimals=2):
    a,m,b=(0. if round(float(x),decimals)==0 else x for x in q)
    return f"{m:.{decimals}f}  [{a:.{decimals}f}, {b:.{decimals}f}]".replace("-","−")


def methods(book):
    book.start("設計   /   観測の役割","同じ惑星、別のトランジット",
               "G1 の列別情報を残すことで、別の日に測るビン内の波長構造をよりよく予測できるかを調べる。")
    book.table(122,[44,94,98,107,64,88],["役割","観測日 UTC","JWST 観測","モード","積分数","扱い"],[
        ["G1","2024-07-13","04105-o002","G395H","5,218","推定"],
        ["G2","2024-07-18","04105-o001","G395H","5,218","検証用に留保"],
        ["S","2025-08-08","05924-o001","SOSS 1次","2,326","共通の補助"],
        ["M","2024-10-29","02950-o003","LRS","15,229","追加解析"]],25,9.1,(1,))
    book.paragraph(261,["観測番号の順序と時系列は逆で、先の G1 を推定回とした。G2 で利用したのは公開目録の情報だけ。",
        "S は G1 の約391日後に観測された。検証対象は独立した訪問であり、実時間の予報ではない。",
        "担当者は G2 と両回の結合結果を未閲覧で、既知の結果を手法や対象の選択に用いていないと申告した。"],9.2)
    book.heading(335,"列ごとの光度曲線から深さを測る")
    book.paragraph(361,["推定用の21分割ファイルは MAST の Stage 2b X1DINTS（JWST 3.0.0、jwst_1584.pmap）。",
        "検出器別に開始区間と外れ値を除き、白色光で時刻、継続時間、周縁減光の補正を推定した。",
        "基線は二次式と指数ランプ。黒点横断候補を5σで探索したが、採用したデータに該当する横断はない。",
        "同じ光度曲線から列ごとの通過深さを求め、白色光の形状推定の誤差を共分散へ一次伝播した。"],9.1)
    rows=[]
    for k,inst in (("G1","nrs1"),("G1","nrs2"),("S","nis"),("M","mirimage")):
        key = "2" if k=="G1" else "1"
        raw = read(WORK/f"raw{k}1/qc.json")[inst]
        q = read(WORK/f"white{k}{key}/fits.json")[inst]
        meas=read(WORK/f"design1/{k}.json")["checks"][inst]
        lo,hi=raw["interval"]
        rows.append([inst.upper(),f"{lo:.3f}–{hi:.3f}",f"{raw['n']:,}",f"{q['good']:,}",
                     f"{q['pre_min']:.1f} / {q['post_min']:.1f}",f"{meas['linear_shift_ppm']:+.1f}"])
    book.table(445,[81,109,59,67,104,91],
       ["検出器","波長 (µm)","列","採用時点","前 / 後 (分)","基線差 (ppm)"],rows,23,8.7)
    book.paragraph(572,["前 / 後はトランジット外の長さ。基線差は一次式に替えたときの深さの加重平均の変化。",
       "とくに G1 は後側が約20分と短い。検出器の時間相関や基線が波長構造に残る可能性がある。"],9.1)
    book.heading(632,"ノイズをどう検証したか")
    book.paragraph(658,["時間を180秒ごとのブロックに分け、交互の組で列間の指数相関を推定・検証した。低次の共通変動と",
       "白色光からの誤差も加えた。隣接差を調べ、誤差に NRS1 で1.03、NRS2 で1.09、S で1.01を掛けた。",
       "M は列ごとに300 ppmを二乗和で加えた。各補正は推定用データから選んだ経験的なもの。",
       "G1 の検出器別の交互ブロックRMS比は0.991と1.000。測定系の長期変動までは保証しない。",
       "G2 の設計には G1 の波長、マスクと共分散を固定した。5日間で同じ黒点や系統誤差が残る可能性もある。"],9.15)

    book.start("設計   /   物理と統計","比較で変えるのは G395H の標本化",
               "光学分解能は共通。データ、モデル、共分散を同じ線形変換に通し、各条件で尤度を一度だけ計算する。")
    book.heading(120,"4つの事後分布と MIRI による追加の2条件")
    book.table(146,[69,105,119,208],["条件","G1","補助データ","目的"],[
        ["B","A y₁  165点","なし","R = 300 のビン平均"],
        ["N","y₁  3,201列","なし","全ての採用列"],
        ["B+S","A y₁","S  176点","共通の短波長情報を加える"],
        ["N+S","y₁","S  176点","B+S との差が主比較"],
        ["+M","上記の広帯域対","S と M  46点追加","LRS は探索的に比較"]],21,9.1,(2,3))
    book.paragraph(287,["検出器ごとに最初の採用波長を λ₀ として、floor(300 ln(λ/λ₀)) で分けた。欠測をまたがず、",
        "設計分散の逆数で規格化した平均行列 A を構成。平均の共分散は A C Aᵀ。N に平均を重ねて使わない。",
        "別日に採点するのは各ビンの定数成分を除いた直交コントラスト z = H y₂。ビン内 k 列から k−1 成分を得る。"],9.1)
    book.box(L,356,R-L,64,PALE)
    book.text(L+12,364,"ΔS = ln p(z | N+S) − ln p(z | B+S)      Δ0 = ln p(z | N) − ln p(z | B)",12,BLUE,True)
    book.text(L+12,391,"単位は nat。正なら列別の予測を支持する。G2 のビン平均では条件付けない。",9.2)
    book.heading(443,"大気と観測の事前分布")
    book.paragraph(470,["ExoJAX の線ごとの吸収を使う。等温、静水圧、球対称、重力可変の透過モデル。大気は全訪問で共有。",
        "温度 500–1,350 K、1 barでの惑星半径 / 恒星半径 0.035–0.09、log₁₀ 雲頂圧力 (bar) −8–0。",
        "H2O、CO2、CO、CH4、SO2、H2S の各 log₁₀ 体積混合比は −12〜−1.5。以上は独立な一様分布。",
        "残りは H2 と He を85対15で配分。衝突誘起吸収、レイリー散乱、灰色の不透明な雲頂を含む。",
        "PHOENIX の光球は4,800 K。共通の黒点温度差は200–1,500 K、訪問ごとの被覆率は0–20%で一様。",
        "通過弦は静穏と仮定。ガウス型の装置応答と有限の画素幅を通し、遮られる光子数と全光子数の比を取る。",
        "検出器・訪問別にゼロ点200 ppm、波長0.2画素、対数線幅0.1の独立な正規誤差。後二者は一次近似。",
        "G2 は新しい被覆率と較正誤差を積分し、正規化項を含む結合密度を事後標本の重みで混合する。"],9.15)
    book.heading(637,"外部から固定した値と限界")
    book.paragraph(663,["周期4.88780228日、基準時刻 BJD 2456218.866182、e = 0.26459、a/R★ = 14.68、傾斜角89.05°。",
       "惑星質量0.07362426木星質量、恒星半径0.76934太陽半径。出典は Chachan ほか (2019)、",
       "Huber ほか (2017)、Yee ほか (2018)。JWST 以前の値に固定し、これらの不確かさは伝播していない。",
       "周縁減光は灰色大気の二次則を補正した。検出器をまたぐ恒星モデル誤差や時間変動する大気は未解決。",
       "正確な境界、速度、光度曲線の式、外部データの由来は hatp11b/design.md に記録した。"],9.2)


def parameters(book):
    fit=read(WORK/"bands1/fit.json")
    p=fit["posterior"]
    def table(y,arms,keys):
        rows=[]
        for k in keys:
            def format_one(arm):
                if k in ("fS","fM") and k[1] not in arm:
                    return "—"
                t=np.array(p[arm][k])
                if k.startswith("f"):
                    t*=100.
                return interval(t,4 if k=="radius" else 0 if k in ("T","dT") else 1 if k.startswith("f") else 2)
            rows.append([LABELS.get(k,k)]+[format_one(a) for a in arms])
        widths=[90]+[421/len(arms)]*len(arms)
        return book.table(y,widths,["量",*map(title,arms)],rows,22.2,8.3)
    book.start("推定   /   周辺事後分布","大気組成と恒星黒点の不確かさ",
               "中央値と点ごとの90%信用区間 [5%, 95%]。分子は log₁₀ 体積混合比。使用しない訪問の被覆率は空欄。")
    book.heading(119,"主解析の4条件")
    table(144,fit["arms"][:4],list(p["B"])[:-1])
    book.heading(455,"MIRI LRS を含めた追加解析")
    a,b=fit["arms"][-2:]
    keys=list(p[a])
    def cell(k,arm):
        q=np.array(p[arm][k])
        return interval(q*100 if k.startswith("f") else q,
                        4 if k=="radius" else 0 if k in ("T","dT") else 1 if k.startswith("f") else 2)
    rows=[]
    for i in range(7):
        row=[]
        for j in (i,i+7):
            if j>=len(keys):
                row.extend(["","",""])
                continue
            k=keys[j]
            row.extend([LABELS.get(k,k),cell(k,a),cell(k,b)])
        rows.append(row)
    book.table(481,[74,94,94,77,94,94],["量","B+S+M","N+S+M","量","B+S+M","N+S+M"],rows,22,7.7)
    book.paragraph(684,["R₁ は1 barでの半径。H2S は全条件で自由とした。広い区間や上限に近い中央値の解釈には注意が必要。",
        "N+S の黒点温度差は上限1,500 Kに近く、G1 の被覆率も高い。恒星の効果と大気組成には縮退がある。",
        "S を加えると H2O の中央値は動くが、低い混合比も広く許す。M を加えると温度が下限に近づく。",
        "各条件で同じ物理モデルを用いた。これらは推定回の結果であり、別日の予測の成否を示す量ではない。"],9.1)


def anticipation(book):
    root=WORK/"risk1"
    info=read(root/"risk.json")
    overlap=read(WORK/"overlap1/overlap.json")
    details=read(WORK/"detail1/detail.json")
    assert digest(root/"simulated.npz")==info["sha256"]
    with np.load(root/"simulated.npz") as f:
        sample=f["delta"][0,:,1]
    book.start("合成試験   /   予測の区別","2通りの予測はどれほど違うか",
               "全て仮想データ。G1 と S から求めた2つの予測分布を生成元に、各1,024回の別日観測を模擬した。")
    book.heading(121,"仮想観測ごとの主指標  ΔS")
    ax=book.axes(155,152,"頻度  (%)","ΔS  (nat)      正の値は N+S を支持")
    bins=np.linspace(min(sample),max(sample),49)
    for y,c,k in zip(np.split(sample,2),(RED,BLUE),("B+S","N+S")):
        freq,edges=np.histogram(y,bins)
        ax.stairs(100.*freq/len(y),edges,fill=True,color=c,alpha=.16)
        ax.stairs(100.*freq/len(y),edges,color=c,lw=1.4,label=k+" から生成")
    ax.axvline(0.,color=INK,lw=.7,ls="--")
    ax.legend(fontsize=8.2,loc="upper left",frameon=False)
    rows=[]
    for k,t in info["generators"].items():
        q=np.array(t["q"])
        rows.append([title(k),interval(q[:,1],3),f"{100*t['positive'][1]:.1f}%",
                     f"{100*t['pass_both']:.1f}%", f"{t['spread95'][1]:.3f}"])
    book.table(360,[73,144,85,105,104],["生成元","ΔS 中央値 [5%, 95%]","ΔS > 0","両変位より大","積分差95%点"],rows,24,8.8)
    book.paragraph(449,["各仮想観測を同じ2つの事後分布で採点した。±8列の対照は検出器内で共通の有効列に限定し、",
             "波長端を折り返さない。表の積分差は独立な2つの推定結果で求めた ΔS の絶対差（nat）。"],9.1)
    book.heading(512,"両予測の重なり")
    values,err=overlap["estimates"],overlap["simulation_se"]
    book.box(L,538,R-L,69,PALE)
    book.text(L+12,546,f"最適な判別の正答率    {100*values[2]:.2f}%   ± {100*err[2]:.2f} ポイント",13,BLUE,True)
    book.text(L+12,575,"どちらから生成されたかを等確率で問う場合。±はこの合成試験に由来する標準誤差の目安。",9)
    sep=details["separation"]
    sig=details["signal"]
    book.paragraph(622,[
       f"予測平均の差を雑音で白色化して長さを測ると、G1 単独で{sep['N']:.3f}、S を加えても{sep['NS']:.3f}。",
       f"N+S が真の生成分布なら ΔS の期待値は約{values[0]:.4f} nat、B+S が真なら約−{values[1]:.4f} nat。",
       "等重みの混合分布で積分し、密度比を使って期待値の推定誤差を抑えた。生成元を特定できる確率は、",
       "混合分布上の (1 + |tanh(ΔS/2)|) / 2 の平均。モデルの共通誤差はこの実験では評価できない。",
       f"予測する構造の強さは B+S で{interval(sig['BS']['norm'])}、N+S で{interval(sig['NS']['norm'])}。",
       "強さは設計共分散で白色化した構造の長さ。較正と測定の誤差を加える前に評価した。",
       "実際の改善を測るには、開封条件を満たした独立観測が必要になる。"],9.1,step=19)


def fmt(value,error):
    return f"{value:+.3f} ± {error:.3f}".replace("-","−")


def evidence(book,gas,summary):
    book.start("推定   /   分子の比較","ビニングは分子別の証拠をどう変えたか",
               "同じ観測について、6分子を含むモデルと1分子だけを除いたモデルの周辺尤度を比較した。")
    book.heading(122,"分子を含めたときの log Bayes factor")
    rows=[[g,*[fmt(row["logbf"][j],row["se"][j]) for j in range(4)]] for g,row in gas.items()]
    book.table(150,[65,109,109,114,114],["分子","B","N","B+S","N+S"],rows,23,9.1)
    book.paragraph(302,["正の値はその分子を含むモデルを支持する。全て自然対数。比較する事前分布は共通で、除いた分子だけ",
        "存在量をゼロに固定した。条件ごとに別の積分を行い、サンプルを共有する場合も重みを正規化し直した。"],9.1)
    book.heading(362,"列別にしたときの log Bayes factor の増減")
    rows=[]
    for g,r in gas.items():
        rows.append([g,fmt(r["change"][0],r["change_se"][0]),fmt(r["change"][1],r["change_se"][1]),
                     fmt(r["wide"][0],r["wide_se"][0]),f"{summary['abundance_median_shift'][g][1]:+.2f}"])
    book.table(390,[64,110,110,112,115],["分子","D0   N − B","DS   NS − BS","DS − D0","中央値差 (dex)"],rows,23,9.1)
    book.paragraph(543,["中央値差は log₁₀ 体積混合比の中央値の差（N+S − B+S）。CO2 では列別にすると対数ベイズ因子が下がり、",
        "SOSS を加えると下がり幅が小さくなる。D は推定回の変化で、別日の予測対数密度の差 Δ とは区別する。"],9.2)
    book.heading(596,"MIRI LRS を両方に加えた場合")
    rows=[[g,fmt(t["logbf"][4],t["se"][4]),fmt(t["logbf"][5],t["se"][5]),
           fmt(t["change"][2],t["change_se"][2]),fmt(t["wide"][1],t["wide_se"][1])] for g,t in gas.items()]
    book.table(621,[61,111,111,114,114],["分子","B+S+M","N+S+M","DSM","DSM − DS"],rows,20,8.7)
    book.paragraph(752,["±は数値標準誤差の目安。2組の独立な積分間の標準誤差と、重みから求めた誤差の大きい方を採用。",
        "観測モデルの系統誤差や事前分布の選択による不確かさは別にある。単一分子の発見判定には用いない。"],8.75,MUTED,16)

    book.start("感度試験   /   推定データ","推定条件を変えたときの分子別の変化",
               "表は全て DS（nat）。同じ SOSS を加えた2条件について、列別とビン平均での log Bayes factor の差を示す。")
    names=dict(R100="R = 100",R600="R = 600",phase="ビン境界を半幅移動",diagonal="対角共分散",
               long="長い列間相関を追加",double="誤差を2倍",linear="一次の時間基線",masked="黒点横断をマスク",
               **{"shift+":"波長 +0.2画素","shift-":"波長 −0.2画素","LSF+":"対数線幅 +0.1","LSF-":"対数線幅 −0.1"},
               S_core="S の1.0–2.4 µmのみ",temperature="黒点温度差 ≤1,200 K",coverage="G1 被覆率 ≤15%",
               triangular="上限へ線形に減る密度")
    table=[["主解析",*[f"{gas[g]['change'][1]:+.2f}" for g in GASES]]]
    def number(r):
        if not r["source"]:
            return "—"
        return f"{r['delta']:+.2f}"+(" *" if r["source"]=="supplement" else "")
    for key,label in names.items():
        table.append([label,*[number(summary["controls"][key][g][1]) for g in GASES]])
    book.table(121,[163,69,69,69,69,69],["条件",*GASES],table,21,8.9,(0,))
    book.paragraph(510,["* は元の標本の数値精度が不足し、条件を追加した提案分布で独立に積分した値。— は精度不足で保留。",
        "有効数500以上、最大重み0.05以下、2推定の DS 差0.5 nat以下を確認した。元の結果も記録に保持。",
        "S の範囲を絞ると追加の全分子モデルでも有効数が490にとどまり、元の積分が不十分な3分子を保留した。",
        "下3行は G1 の推定結果を見てから追加した恒星事前分布の診断。主解析の採用条件は変えていない。",
        "最終行では温度差と各訪問の被覆率に、下限で最大、上限でゼロの独立な三角分布を用いた。"],9.0,step=16)
    book.heading(597,"LRS の扱いを変えた場合   DSM")
    table=[["主解析",*[f"{gas[g]['change'][2]:+.2f}" for g in GASES]]]
    for k,label in (("M_long","7 µm 以上だけ"),("M_raw","300 ppmの追加なし")):
        table.append([label,*[number(summary["controls"][k][g][2]) for g in GASES]])
    book.table(622,[163,69,69,69,69,69],["条件",*GASES],table,21,8.9,(0,))
    book.paragraph(726,["基線は光度曲線の時間方向、波長ずれと線幅は装置応答に加えた摂動。後二者は G395H のみ。",
        "相関・誤差・基線を変える試験では両条件に同じ変更を適用した。S や M の除外領域も両側で同一。",
        "黒点横断を同定しなかったためマスク試験は主解析と一致する。SO2 の DS はビン境界の移動で符号が変わる。"],8.95,MUTED,16)


def convergence(book,gas,summary,grids):
    book.start("数値検証   /   積分と格子","推定が数値計算にどれだけ依存するか",
               "各条件に共通の候補点を使い、条件ごとに独立に規格化。分子を除いたモデルは別に標本化した。")
    book.heading(122,"独立な2組の積分と重みの偏り")
    stats=read(WORK/"gas1/gas.json")
    fits={"全分子":stats["full"],**{k+" 除外":t["omission"] for k,t in gas.items()}}
    rows=[]
    for label,q in fits.items():
        diff=np.array(q["z_runs"])-q["guide_runs"]
        rows.append([label,f"{sum(q['counts']):,}",f"{min(q['ess']):,.0f}",
                     f"{max(q['peak'])*100:.2f}%", f"{max(q['spread']):.3f}",
                     f"{abs(diff).max():.3f}"])
    book.table(149,[100,76,84,85,85,81],["対象","積分点数","最小有効数","最大重み","組間差","格子補正"],rows,21,8.9,(0,))
    book.paragraph(311,["6条件で集計。組間差は2回の ln Z の最大絶対差、格子補正は候補点用の周波数間引きを解除したときの",
        "最大絶対変化（nat）。主結果は全周波数で再評価済み。初期の一様標本は重みが集中し、推定から外した。",
        "N+S では他方の提案分布で1点が積分の10%を担い得る領域に約2.38%の重みがあり、見落としは排除できない。"],9.0,step=16)
    book.heading(379,"分子別 DS の数値感度   単位 nat")
    table=[]
    for g,item in gas.items():
        r=grids["gas"][g]
        nominal=r["nominal"]["change"][1]
        np.testing.assert_allclose(item["change"][1],nominal,atol=1.e-7,rtol=0.)
        def change(a,b):
            vals=[r[k] for k in (a,b) if k!="nominal"]
            flag=any(t["min_ess"]<500 or t["peak"]>.05 or t["spread"][1]>.5 for t in vals)
            return f"{r[a]['change'][1]-r[b]['change'][1]:+.3f}"+(" *" if flag else "")
        table.append([g,f"{nominal:+.3f}",f"{summary['extra_nominal_minus_reference'][g][1]:+.3f}",
                      change("sparse","nominal"),change("twice","sparse"),change("layers","sparse")])
    book.table(405,[67,80,91,95,88,90],["分子","主解析","別提案との差","温度を粗く","周波数×2","層数×2"],table,22,8.8)
    book.paragraph(553,["主解析以外は表頭の変更による DS の増減。別提案は感度試験用の積分でも同じ主解析を計算したもの。",
        "主解析は温度500–1,350 Kを25 K刻みで補間し、圧力は10⁻¹⁰–1 barを40層に分けた。周波数点数は",
        "G と M で524,288、S で1,048,576。比較用の温度格子は170 K刻みの6点で、温度の列は主解析との差。",
        "右2列はこの6点格子にそろえて周波数と層数を個別に倍増した差。25 K格子での変化と同一とは限らない。",
        f"格子の比較は各組・各モデルで{grids['samples_per_run']:,}点を再標本化した診断。* は有効数や重み、積分間の差に注意を要する。"],9.1,step=17)
    book.heading(656,"独立な参照計算との照合")
    book.paragraph(680,["Planetlib 0.0.1 の球対称透過と大気柱の定義を参照し、透明・不透明極限と圧力単位を確認した。",
        "吸収線は ExoJAX の PreMODIT を使用。圧力広がりは線リストごとに1つの代表値で近似した。",
        "基準大気での ExoJAX 直接計算との差は最大0.00013 ppm未満。18状態で比較した G のRMS差の最大は",
        "温度補間0.088、周波数1.72、層数0.98 ppm。固定した合成例の ΔS 変化は1.36×10⁻⁵ nat以下。",
        "ExoDepot の光子応答との重みの差は L1 で2.41×10⁻⁸以下。合成観測1件での黒点被覆率の6点と12点の",
        "求積差は6.2×10⁻¹¹ nat未満。線リストや光度曲線の系統誤差はこれらの数値検証とは別に残る。"],8.9,step=16)


def percentage(x):
    return f"{100.*x:.1f}%"


def power_tables(book,power):
    rows=power["rows"]
    point=rows["verification-minimum"]
    nulls=dict(flat="ビン内一定",minus8="非反復 −8列",plus8="非反復 +8列",
               spot="黒点のみ",wave="波長の誤差")
    strengths=dict(weak="反復  2.5",minimum="反復  5.0",strong="反復  8.0")
    book.start("合成試験   /   開封前の判定","誤検出率と検出力を分けて検証",
               "5種類の帰無条件で閾値を決め、独立な乱数で検証した。実測の G2 はこの試験には使わない。")
    book.heading(119,"閾値の較正")
    book.paragraph(145,[
        "各条件1,024組。各組について推定側の B、N、B+S、N+S を再推定し、別日の模擬観測を採点した。",
        "帰無条件ごとに ΔS の97.5%点を上側の順序統計量で求め、5つの値とゼロの最大値を閾値とした。"],9.3)
    book.table(192,[91,86,89,89,82,74],["単位 nat",*nulls.values()],
               [["97.5%点",*[f"{power['cutoffs'][k]:.3f}" for k in nulls]]],22,8.5)
    book.heading(260,f"独立な検証組で ΔS が {power['threshold']:.4f} nat を超えた割合")
    table=[]
    for k,label in {**nulls,**strengths}.items():
        q=rows["verification-"+k]
        bound="上 "+percentage(q["upper95"]) if k in nulls else "下 "+percentage(q["lower95"])
        table.append([label,str(q["k"]),percentage(q["rate"]),bound,
                      interval(np.array(q["q"])[:,1],2),percentage(q["supported"])])
    book.table(288,[95,52,61,76,151,76],
               ["条件","件数","超過率","片側95%","ΔS 中央値 [5%, 95%]","重み適合"],table,22,8.5,(6,))
    book.paragraph(499,["各行1,024組。帰無条件は誤検出率の上限が各5%以下、反復強度5は検出力の下限が80%以上で合格。",
        "片側95%限界は二項分布の正確法。閾値と数値積分を固定したときの標本変動を表す。",
        "強度は白色化した構造の長さ。850 K・雲頂1 mbarの大気で粗い形を保ち、細かな構造だけを拡大した。",
        "この拡大は検出力の試験信号であり、単一の大気モデルで実現できるとは限らない。"],9.1,step=17)
    book.heading(586,"計算精度の確認")
    adverse=power["adverse"]
    worst=max(adverse[k]["upper95"] for k in nulls)
    gl=power["gl6"]
    book.paragraph(613,[
        "重み適合は両広帯域推定の有効数が500以上、予測更新後100以上、最大重みが各0.05以下の組の割合。",
        "全ての組を残した。精度が足りない組を帰無では誤検出、反復では見逃しと数えた場合の最悪値は、",
        f"誤検出率上限{percentage(worst)}、強度5の検出力下限{percentage(adverse['minimum']['lower95'])}。",
        f"独立な積分間での ΔS の差の95%点は{power['spread95']:.3f} nat。事前の許容値は0.5 nat。",
        f"新しい黒点被覆率の積分を乱数から6点求積に替えると、ΔS の絶対変化の95%点は{gl['abs_score_change'][1]:.3f} nat。",
        f"6点求積での積分間の差は95%点で{gl['spread95']:.3f} nat。再較正した閾値は{gl['threshold']:.4f} nat。",
        f"強度5の超過率は{percentage(gl['minimum']['rate'])}（下限{percentage(gl['minimum']['lower95'])}）。検出力の条件には届かない。",
        "強度8では初回の重み適合が20%にとどまる。高い超過率だけでは精度を保証できない。"],9.0,step=17)

    book.start("合成試験   /   診断のみ","大気・恒星・ノイズの仮定を変える",
               "各256組。主試験の閾値を固定した。条件によって真の構造の強さも異なるため、単純な順位付けはできない。")
    names=dict(physical="基準大気のまま",haze="ヘイズ追加",gradient="温度勾配",wider="事前範囲の外",
               variable="雲頂の時間変化",methane="CH4 の多い大気",correlated="黒点の被覆率を相関",
               facula="明るい領域の近似",chord="不均一な通過弦",bootstrap="時間ブロックの再標本化",
               broad="装置幅を広く",narrow="装置幅を狭く")
    names.update({"omit"+g:g+" を含まない注入" for g in GASES})
    table=[]
    for name,label in names.items():
        t=rows["diagnostics-"+name]
        q=np.asarray(t["q"])
        table.append([label,interval(q[:,1],2),f"{q[1,0]:+.2f}",percentage(t["rate"]),
                      percentage(t["supported"]),f"{t['abs_change95']:.2f}"])
    book.table(125,[146,130,52,54,67,62],["注入条件","ΔS 中央値 [5%, 95%]","Δ0","超過率","重み適合","差95%点"],
               table,22.6,8.4,(0,9))
    book.paragraph(545,["Δ0 は中央値、差95%点は独立な数値積分間での ΔS の差（nat）。不安定な計算も集計に残した。",
        "CH4 の多い注入と CO2 を除いた注入では重み適合率が特に低い。この2条件の超過率は解釈を保留する。",
        "基準大気では黒点を含む構造の強度は約1.69。組成や被覆率とともに予測の細部も変わる。",
        "勾配は圧力1桁ごとに10 K。雲頂の時間変化は別日だけで0.6桁。装置幅のずれは対数で ±0.1。",
        "時間相関の試験では、G1 の深さに対する残差の寄与を50積分ずつまとめ、独立に再標本化した。"],9.05,step=17)
    book.heading(635,"光度曲線に戻った注入検証")
    book.paragraph(663,["実際の G1 の時間間隔と欠測マスクを使った模擬時系列に、黒点横断のない場合とある場合を注入した。",
        "両検出器とも横断数をそれぞれ0と1と判別した。ビン内構造の白色化残差RMSは0.915と0.965。",
        "この検証は光度曲線から深さを推定する処理を対象とする。上表と前頁の多数の反復は、深さと共分散の",
        "段階から始めた。未較正の画素列から全観測処理を反復したときの検出力は評価していない。"],9.1)


def instrument(book,power):
    book.start("診断   /   較正と混合比","観測のずれと合成大気の回収",
               "上段は推定に使った観測に対する診断。下段は生成時の混合比を固定した合成試験。")
    book.heading(119,"各観測で推定した較正項")
    fit=read(WORK/"bands1/fit.json")["calibration"]
    rows=[]
    for k in ("G_BS","G_NS","S_BS","S_NS","M_BSM","M_NSM"):
        band,arm=k.split("_")
        for i,quantiles in enumerate(fit[k]):
            name={"G":"NRS"+str(i+1),"S":"SOSS","M":"LRS"}[band]
            off,w,s=np.array(quantiles).T
            rows.append([name,title(arm),interval(off,0),interval(w),interval(s)])
    book.table(146,[66,65,110,135,135],["観測","条件","ゼロ点 (ppm)","波長ずれ (画素)","対数線幅のずれ"],
               rows,21.3,8.7,(2,3,5,7))
    eng=read(WORK/"engineering1/diagnostics.json")
    drift=[eng[k]["checks"]["raw_gradient_pixels"]["slow_sd"] for k in ("nrs1","nrs2","nis","mirimage")]
    book.paragraph(354,[
        "値は中央値 [5%, 95%]。G の B+S はビン平均、N+S は列別データで較正を条件付けた。",
        "波長・対数線幅は事前の標準偏差0.2画素・0.1に比べて事後分布の幅が大きくは縮まらない。",
        "恒星フラックスの勾配から見積もった相対変位を120秒幅で平滑化し、時間基線を除いた標準偏差は",
        "NRS1、NRS2、S、M の順に "+ "、".join(f"{x:.5f}" for x in drift)+" 画素。絶対的な波長較正とは異なる。",
        "S には次数混入補正の精度警告がある。S を含む推定では、とくに黒点と短波長の解釈に注意を要する。"],9,step=17)
    book.heading(460,"基準大気からの合成注入で混合比はどこまで戻るか")
    base=power["rows"]["diagnostics-physical"]
    from atmosphere import START
    rows=[]
    for i,g in enumerate(GASES):
        omitted=power["rows"]["diagnostics-omit"+g]
        rows.append([g,f"{START[3+i]:.1f}",f"{base['abundance_mean'][i]:.2f}",
                     percentage(base["cdf90"][i]),f"{omitted['abundance_mean'][i]:.2f}"])
    book.table(488,[82,81,106,121,121],["分子","真値","事後平均","90%区間に含む率","除外注入の平均"],rows,21.5,8.7)
    book.paragraph(634,[
        "混合比は log₁₀ 体積混合比。強度を拡大しない基準大気を使い、256組の N+S の事後平均を平均した。",
        "90%区間に含む率は固定した真値が各回の事後分布の5–95%に入った割合。事前分布全体を使った",
        "較正試験ではない。右端はその分子だけを入れずに注入し、全分子を自由にした推定の平均。",
        "存在量ゼロは連続な事前分布の範囲外なので、この列から分子の有無や誤検出率は決められない。",
        f"基準大気で重みの条件を満たした組は {percentage(base['supported'])}。全ての組を含めた診断として示した。",
        "観測の反復をしても共通の系統誤差が残れば、合成注入と同じ性能を得られる保証はない。"],9,step=17)


def observations(book):
    root=WORK/"bands1"
    if digest(root/"bands.npz") != read(root/"fit.json")["sha256"]:
        raise ValueError("Changed credible bands")
    detail=read(WORK/"detail1/detail.json")
    with np.load(root/"bands.npz") as bands:
        measurement(book,bands,detail,"G","B","N","mean")
        for det in (1,2):
            measurement(book,bands,detail,"G","NS","BS","native",det)
        measurement(book,bands,detail,"S","NS","BS","mean")
        measurement(book,bands,detail,"M","NSM","BSM","mean")
        forecast(book,bands,detail)


def precision(book,power):
    info=read(WORK/"precision1/precision.json")
    if power["threshold"]!=info["threshold"]:
        raise ValueError("Diagnostic cutoff differs from the original")
    rows=power["rows"]
    book.start("合成試験   /   追加診断","差が正でも改善と判定できない理由",
               "実測の G2 は未開封。下図は最初の3組の数値積分で得た独立な検証用シミュレーションの結果。")
    book.heading(118,"各目盛より大きい ΔS が得られた割合")
    ax=book.axes(153,165,"超過率  (%)","対数予測密度の差  ΔS  (nat)")
    with np.load(WORK/"testPower1/scores.npz") as f:
        d=f["delta"][:,1]
    samples={row["case"]:np.sort(d[row["start"]:row["end"]])
             for row in read(WORK/"pairs1/pairs.json")["ledger"] if row["phase"]=="verification"}
    styles=[("flat","ビン内一定",RED,"-"),("wave","波長の誤差",INK,":"),
            ("minimum","反復  5",BLUE,"-"),("strong","反復  8",MUTED,"--")]
    for key,label,color,ls in styles:
        x=samples[key]
        ax.step(np.r_[min(x[0],-.6),x,max(x[-1],3.2)],
                100.*np.r_[1.,1.-np.arange(1,len(x)+1)/len(x),0.],where="post",
                color=color,ls=ls,lw=1.45,label=label)
    ax.axvline(0.,lw=.7,color=INK)
    ax.axvline(power["threshold"],lw=1.,ls="--",color=RED)
    ax.set(xlim=(-.6,3.2),ylim=(-2.,102.))
    ax.legend(frameon=False,loc="upper right",fontsize=8.2)
    book.paragraph(366,[
        "黒の縦線はゼロ。差が正となる割合は、ビン内一定で76.4%、反復強度5で95.3%となった。",
        f"橙の破線は較正で固定した {power['threshold']:.4f} nat。これを超える割合はそれぞれ1.5%と38.2%まで下がる。"],9.1)
    book.heading(415,"SOSS を加える効果と数値積分を追加したときの変化")
    cases=dict(flat="ビン内一定",minus8="非反復 −8列",plus8="非反復 +8列",spot="黒点のみ",
               wave="波長の誤差",weak="反復  2.5",minimum="反復  5.0",strong="反復  8.0")
    table=[]
    for key,label in cases.items():
        row=info["mc"][key]
        y=rows["verification-"+key]
        table.append([label,f"{y['q'][1][0]:+.2f}",f"{y['q'][1][1]:+.2f}",
                      interval(row["original_paired"]),str(row["before_hits"])+" → "+str(row["after_hits"]),
                      f"{row['pooled_vs_original95']:.3f}"])
    book.table(442,[94,52,50,131,98,86],
        ["条件","Δ0","ΔS","ΔS − Δ0 [5%, 95%]","超過数の変化","変化の95%点"],table,21.6,8.6,(6,))
    v=info["mc"]["minimum"]
    book.paragraph(649,[
        "中央の3列は初回の中央値（nat）。差は同じ合成例の対で計算。反復強度5では SOSS を両方に加えると、",
        "列別にする利得が小さくなった。これは指定した注入条件での結果で、指標の選び直しには用いない。",
        f"右2列は初回の精度不足を受けた追加診断。独立な4組目の {info['points']:,} 点を加え、閾値は固定した。",
        "超過数は各1,024組での前後。最右列は |ΔS の変化| の95%点（nat）。初回の判定は維持する。",
        f"強度5で判定が入れ替わったのは {v['different_hits']} 組。重みが条件を満たした割合は追加後でも {percentage(v['pooled_supported'])}。",
        "同じ合成観測を再計算したため、独立な観測データが増えたことにはならない。"],8.95,step=17)


def finding(book,power,gas,flags):
    """Summarize the hold using only training results and simulated outcomes."""
    point=power["rows"]["verification-minimum"]
    base=read(WORK/"detail1/detail.json")
    values=read(WORK/"overlap1/overlap.json")
    book.start("独立トランジット検証   /   結論","別の日の予測は改善したか",
        "HAT-P-11 b    ｜    G395H の列別データ（N）と R ≈ 300 のビン平均（B）で、同じ SOSS（S）を加えて比較した。")
    book.box(L,121,R-L,91,PALE)
    book.text(L+13,130,"判定保留    検証回 G2 は未開封",16,BLUE,True)
    book.text(L+13,161,"主指標 ΔS と副指標 Δ0 の実測値・誤差は未取得。改善の有無はまだ分からない。",10,INK,True)
    book.text(L+13,184,"検証回の平均・誤差・光度曲線は全て隔離し、合成試験の結果に従って開封を見送った。",9.5)
    book.heading(235,"開封前の合成試験で満たすべき条件")
    nulls=[power["rows"]["verification-"+k] for k in power["cutoffs"]]
    worst=max(q["upper95"] for q in nulls)
    adverse=power["adverse"]
    bad=max(adverse[k]["upper95"] for k in power["cutoffs"])
    lower=adverse["minimum"]["lower95"]
    rows=[
        ["誤検出率の最大上限","5% 以下",percentage(worst),"false_alarms"],
        ["強度5での検出力の下限","80% 以上",percentage(point["lower95"]),"power"],
        ["独立な数値積分の差の95%点","0.5 nat 以下",f"{power['spread95']:.3f} nat","replication"],
        ["精度不足の組も不利に数えた上下限","5% 以下 / 80% 以上",
         percentage(bad)+" / "+percentage(lower),"support"]]
    for row in rows:
        row[-1]="通過" if flags[row[-1]] else "未達"
    book.table(261,[179,130,138,64],["検査","合格条件","合成試験","判定"],rows,24,9,(1,))
    book.paragraph(395,[
        f"強度5の注入で閾値 {power['threshold']:.4f} nat を超えたのは {point['k']:,} / 1,024 組（{percentage(point['rate'])}）。",
        "上下限は片側95%の二項信頼限界。合成試験の数値精度やモデルの誤りは、この限界の外にある。",
        "検証回で比較するのは3,036個のビン内成分の同時予測。ΔS が正なら N+S が B+S より優れる。"],9.15)
    book.heading(470,"推定回から見積もった別日の予測の違い")
    sig=base["signal"]["NS"]
    book.paragraph(496,[
        f"設計ノイズで白色化した構造の強度は N+S で {interval(sig['norm'])}（中央値と90%範囲）。強度5はこれより大きい。",
        f"構造のRMSは約 {sig['rms'][1]:.1f} ppm。測定誤差は成分あたり中央値 {base['median_noise_ppm']:.0f} ppm。",
        f"仮想観測の生成元を N+S と B+S から当てる最適な正答率は {100*values['estimates'][2]:.2f}% ± {100*values['simulation_se'][2]:.2f} ポイント。",
        "2つの予測は似ている。正答率の ± はシミュレーションの標準誤差で、実際の別日の成績は表さない。"],9.25)
    book.heading(589,"推定回に限った分子別の変化")
    book.table(616,[102,82,82,82,82,82],["単位 nat",*GASES],[
        [k,*[fmt(gas[g]["change"][j],gas[g]["change_se"][j]) for g in GASES]]
        for j,k in enumerate(("N − B","N+S − B+S"))],23,8.6,(1,))
    book.paragraph(700,[
        "分子を含める対数ベイズ因子の変化。± は積分による数値標準誤差。分子検出の有意度とは異なる。",
        "推定は G1（2024年7月13日）を使用。S は約391日後。MIRI LRS は両側に加えた追加解析で扱う。",
        "恒星黒点の事前分布や時間基線への依存も調べた。1天体からサーベイ全体への一般化はできない。"],9.15)


def record_page(book,reg,lock):
    book.start("記録   /   検証手順","MCEG の判断と再現方法",
               "MCEG 0.5.0 の調査記録に各判断と根拠を残した。予測は G1 から構成した検証用の設計に対して登録した。")
    book.heading(121,"開封に必要な3つの判断")
    book.table(148,[145,112,254],["判断点","選択","意味"],[
        ["sample/cohort","hatp11b_only","調査の優先順で1天体に限定"],
        ["sampling/estimator","helmert","ビン内の直交成分を結合採点"],
        ["prediction/release",reg["action"],"検証回は未開封のまま維持"]],23,9,(2,))
    book.paragraph(254,[
        "採択と指標を推定の前に記録した。観測を使った設計調整は推定用の G1、S、M に限った。",
        "担当者の申告で既知結果の利用を確認した。AI の事前学習に関する独立性までは保証できない。",
        "G2 は露光目録だけを照合した。G2 の予測は G1 と同じ列、画素境界、波長、設計誤差に固定した。"],9.15)
    book.heading(326,"登録した予測と安全確認")
    book.paragraph(352,[
        "独立な2組の推定から6条件の予測を固定。訪問別の識別子、入力、コード、実行環境、対照と閾値を照合。",
        "ローダーは判断の有無と選択肢を別々に検査する。全条件が通った場合だけ、最初の取得に先立ち",
        "排他的にアクセス記録を作成する。取得に失敗しても2回目は拒否する。実際の初回アクセス記録はない。",
        "合成環境で未登録・改変・訪問違い・検出力不足・失敗後の再開封など11通りを検査した。",
        "本番では保留の判断により、アクセス前の検査で拒否されることを確認した。"],9.05,step=17)
    book.box(L,454,R-L,85,LIGHT)
    book.text(L+10,463,"予測の登録    "+reg["trial"],9,INK,True)
    for j,(key,path) in enumerate((("固定記録",reg["freeze"]),("予測",lock["forecast"]),("検出力",lock["power"]))):
        book.text(L+10,484+j*15,key,8.1,MUTED,True)
        book.text(L+72,484+j*15,"SHA-256   "+path,8.05,INK)
    book.heading(561,"解析サーバーでの読み取り専用の照合")
    book.paragraph(586,["transmission/survey/ を起点に、hatp11b/README.md の環境と非公開の試行データを使用。",
        "source hatp11b/env.sh",
        "python -IB -m mceg state mceg/studies/survey.yaml --require-decision prediction/release",
        "JAX_PLATFORMS=cpu python -B hatp11b/audit.py --registration --trials --arrays",
        "JAX_PLATFORMS=cpu python -B hatp11b/audit.py --commands"],9.1,step=18)
    book.paragraph(692,["登録は mceg/evidence/registration11.json、判断は mceg/contracts/release11.yaml に収録。",
        "手順と検出力の条件は hatp11b/design.md、追加検査は supplement.md。試行には失敗・中断を含む。",
        "ExoDepot の提案分布の検査を別天体に適用した。予測同士の区別には別の検査が必要だった。",
        "共通ライブラリへの採否と他天体での検出力の比較は、サーベイで継続する課題である。"],8.95,MUTED,17)


def report():
    from gate import LEDGER
    from audit import registration
    reg,lock=registration()
    root=WORK/reg['job']
    flags=read(root/"checks.json")
    if reg["action"]!="defer" or LEDGER.exists() or all(flags.values()):
        raise ValueError("Use this report only for a verified hold")
    power=read(root/"power.json")
    gas=read(WORK/"gas1/gas.json")["gas"]
    summary=read(WORK/"summary1/summary.json")
    grids=read(WORK/"gridEffect1/effect.json")
    with PdfPages(OUT/"JWST_HATP11b_native_vs_binned_ja.pdf",
                  metadata={"Title":"HAT-P-11 b ｜ 別の日の予測は改善したか",
                            "Subject":"JWST G395H, SOSS and LRS","CreationDate":None}) as pdf:
        book=Book(pdf)
        finding(book,power,gas,flags)
        methods(book)
        parameters(book)
        evidence(book,gas,summary)
        observations(book)
        anticipation(book)
        power_tables(book,power)
        precision(book,power)
        instrument(book,power)
        convergence(book,gas,summary,grids)
        record_page(book,reg,lock)
        book.close()
        print("Report pages",book.number)


if __name__ == "__main__":
    if sys.argv[1]=="charts":
        with PdfPages(OUT/"draft.pdf") as pdf:
            book=Book(pdf)
            methods(book)
            parameters(book)
            anticipation(book)
            observations(book)
            book.close()
    elif sys.argv[1]=="full":
        report()
    else:
        raise ValueError("Choose charts or full")
