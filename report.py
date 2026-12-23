"""Create tables, plots and a two-page report from the measured bad-pixel counts."""
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

OUT=Path("results")
METHODS=("SAD","Census","SGBM")
WINDOWS=(5,9,15)
SCENES=("Adirondack","Jadeplant","Motorcycle","Piano","Recycle")

def summarize(rows, out=OUT):
    OUT = Path(out)
    totals=defaultdict(lambda:[0,0])
    scene_rates={}
    for row in rows:
        r=(row["method"],int(row["window"]),row["region"])
        totals[r][0]+=int(row["bad"]);totals[r][1]+=int(row["pixels"])
        if row["window"]==9 and row["region"]=="all":
            scene_rates[(row["scene"],row["method"])]=float(row["bad_pct"])
    def rate(method,window,region):
        a,b=totals[(method,window,region)]
        return 100*a/b if b else float("nan")
    data=[]
    for method in METHODS:
        for k in WINDOWS:
            data.append({"method":method,"window":k,**{r:rate(method,k,r) for r in ("all","edge","flat")}})
    with (OUT/"window_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["method","window","all","edge","flat"]);w.writeheader();w.writerows(data)
    (OUT/"summary.json").write_text(json.dumps(data,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.2),constrained_layout=True,sharey=True)
    colors=["#a65131","#c18f36","#3b7393"]
    for ax,region in zip(axes,("edge","flat")):
        for name,color in zip(METHODS,colors):
            ax.plot(WINDOWS,[rate(name,k,region) for k in WINDOWS],marker="o",label=name,color=color)
        ax.set(xticks=WINDOWS,xlabel="Window size (px)",title=region.title()+" pixels")
        ax.grid(alpha=.25);ax.legend(fontsize=8)
    axes[0].set_ylabel("Bad-pixel rate (%)")
    fig.savefig(OUT/"window_effect.png",dpi=180)
    plt.close(fig)

    c=Canvas("report.pdf",pagesize=A4)
    c.setTitle("CV-102 | Stereo depth with block matching")
    ink="#172840"; accent="#a65131"; pale="#f1f5f9"
    def text(x,y,s,sz=10.6,bold=False,color=ink):
        c.setFillColor(HexColor(color));c.setFont("Helvetica-Bold" if bold else "Helvetica",sz)
        c.drawString(x,y,s)
    def header(page,title):
        c.setFillColor(HexColor(ink));c.rect(0,806,595,36,fill=1,stroke=0)
        text(38,820,"CV-102 / COMPUTER VISION                                  AL-FARABI UNIVERSITY",10,True,"#ffffff")
        text(38,770,title,24,True)
        text(38,747,"Jafar Younis Razzaq Shaboot Al-Rikabi",11)
        text(38,24,"COM404  |  Geometry & matching",9)
        text(527,24,f"{page} of 2",9,True)
    def head(y,s):
        text(38,y,s,14,True,accent)

    header(1,"Stereo depth with block matching")
    head(708,"Problem and dataset")
    text(38,688,"Recover disparity from two rectified camera images and derive metric depth.")
    text(38,671,"Five Middlebury 2014 scenes at quarter resolution: Adirondack, Jadeplant,")
    text(38,654,"Motorcycle, Piano and Recycle. Source: https://vision.middlebury.edu/stereo/submit3/")
    text(38,637,"Ground truth: disp0GT.pfm; evaluation uses finite, non-occluded left-view pixels.")
    text(38,620,"Images are used at their supplied resolution. Search bounds come from calib.txt.")
    head(585,"Methods")
    for y,s in [
        (565,"SAD: sum absolute grayscale differences over 5 x 5, 9 x 9 or 15 x 15 windows."),
        (548,"Census: encode 24 neighbor comparisons in a 5 x 5 descriptor; sum Hamming"),
        (531,"distances over the same matching windows. Both use minimum-cost disparity."),
        (514,"SGBM: OpenCV semi-global matching with the same block sizes and P1=8w², P2=32w²."),
        (497,"Depth Z = f B / (d + doffs), using focal length f, baseline B and disparity offset."),
        (480,"Bad2 = 100 x count(|estimated - GT| > 2 px or invalid) / valid pixel count."),
        (463,"Errors use quarter-resolution pixel units; this is a local classroom evaluation.")]:
        # Helvetica supports the superscript 2 in this report.
        text(38,y,s)
    head(426,"Per-scene bad2 (%) at 9 x 9")
    for x,s in zip([38,225,338,449],["SCENE","SAD","CENSUS","SGBM"]):
        text(x,402,s,10,True,accent)
    for i,scene in enumerate(SCENES):
        y=381-23*i
        if i%2==0:
            c.setFillColor(HexColor(pale));c.rect(36,y-5,522,21,fill=1,stroke=0)
        text(38,y,scene,11)
        for x,m in zip([225,338,449],METHODS):text(x,y,f"{scene_rates[(scene,m)]:.2f}",11)
    y=260
    text(38,y,"POOLED",11,True,accent)
    for x,m in zip([225,338,449],METHODS): text(x,y,f"{rate(m,9,'all'):.2f}",11,True,accent)
    text(38,236,f"Pool uses {totals[('SAD',9,'all')][1]:,} labeled, non-occluded pixels; lower is better.",10)
    best=min(METHODS,key=lambda m:rate(m,9,"all"))
    text(38,213,f"At 9 x 9, {best} gives the lowest pooled bad2 rate on these five scenes.",11,True)
    text(38,158,"Sources: Middlebury 2014 https://vision.middlebury.edu/stereo/data/scenes2014/",9)
    text(38,143,"PFM encoding: https://vision.middlebury.edu/stereo/submit3/upload-format.html",9)
    text(38,128,"OpenCV StereoSGBM: https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html",9)
    text(38,106,"AI disclosure: ChatGPT assisted with code, testing, documentation and report preparation.",9)
    c.showPage()
    header(2,"Window size, maps and limitations")
    head(708,"Disparity maps / Jadeplant")
    pic=ImageReader(str(OUT/"Jadeplant_maps.jpg")); iw,ih=pic.getSize()
    sw=510;sh=sw*ih/iw
    c.drawImage(pic,42,688-sh,sw,sh)
    # Keep the table beneath the figure's actual bounding box.
    yy=347
    head(yy,"Pooled bad2 (%) by window and region")
    text(38,yy-18,"Edge: GT four-neighbor change > 1 px; flat: change <= 0.25 px (all neighbors valid).",9.4)
    for x,t in zip([38,156,251,354,458],["METHOD","WINDOW","ALL","EDGE","FLAT"]):
        text(x,yy-39,t,9.5,True,accent)
    for i, v in enumerate(data):
        y=yy-56-i*13.8
        if i%3==0:
            c.setFillColor(HexColor(pale));c.rect(36,y-3,522,13,fill=1,stroke=0)
        for x,t in zip([38,156,251,354,458],[v["method"],str(v["window"]),f"{v['all']:.2f}",f"{v['edge']:.2f}",f"{v['flat']:.2f}"]):
            text(x,y,t,9.6)
    head(155,"Interpretation and limitations")
    changes=[(m,rate(m,15,"edge")-rate(m,5,"edge"),rate(m,15,"flat")-rate(m,5,"flat")) for m in METHODS]
    m,e,f=changes[0]
    text(38,136,f"SAD, 5 to 15 px: edge error changes {e:+.2f} pp; flat error changes {f:+.2f} pp.",10)
    m,e,f=changes[1]
    text(38,120,f"Census: edge {e:+.2f} pp; flat {f:+.2f} pp. Larger windows can mix foreground/background.",10)
    text(38,104,"A constant patch can be ambiguous; census is less sensitive to brightness changes.",10)
    text(38,88,"Occlusions excluded by the mask; invalid predictions within the mask are counted as bad.",10)
    text(38,72,"Residual rectification error, reflective surfaces and repeated textures can degrade matching.",10)
    text(38,56,"Only five scenes and quarter-resolution depth estimates; no full-resolution benchmark claim.",10)
    c.save()

if __name__=="__main__":
    with open(OUT/"bad_pixels.csv") as f:
        rows=[{**r,"window":int(r["window"]),"bad":int(r["bad"]),"pixels":int(r["pixels"]),"bad_pct":float(r["bad_pct"])} for r in csv.DictReader(f)]
    summarize(rows)
