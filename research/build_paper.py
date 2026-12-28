from fpdf import FPDF
from pathlib import Path

class Paper(FPDF):
    def header(self):
        self.set_font('Helvetica','B',9)
        self.set_text_color(0,109,110)
        self.cell(120,8,'EDGEFORGE    /    WORKING PAPER                                      DEC 2026')
        self.cell(48,8,'COMPRESSION STUDY',align='R')
        self.set_draw_color(0,109,110)
        self.line(21,21,189,21)
        self.set_y(28)
    def footer(self):
        self.set_y(-17)
        self.set_font('Helvetica','',9)
        self.set_text_color(65,84,100)
        self.cell(140,6,'github.com/pratikeyyy/EdgeForge     /     research')
        self.cell(28,6,f'{self.page_no():02d}    /    {{nb}}',align='R')
p=Paper()
p.set_margins(21,11,21)
p.set_auto_page_break(False)
p.core_fonts_encoding='cp1252'
p.set_title('Choosing smaller classifiers under an accuracy budget')
src=Path('research/PAPER.md').read_text(encoding='utf8').replace('−','-')
for i,page in enumerate(src.split('\n---\n# Appendix D.')[0].split('\n---\n')):
    p.add_page()
    j=0
    for line in page.strip().splitlines():
        if not line or line.startswith('|--'): continue
        p.set_x(21)
        p.set_text_color(22,45,63)
        if line.startswith('#'):
            k=len(line.split()[0])
            p.set_font('Helvetica','B',[0,21,13,12][k])
            if k>1:p.set_text_color(0,102,105)
            p.ln(3 if k>1 else 0)
            p.multi_cell(168,10 if k==1 else 6,line.lstrip('# '),align='L')
            p.ln(2)
        elif line.startswith('|'):
            cells=line.strip('|').split('|')
            w={3:72,4:53,6:50,7:36,8:34}[len(cells)]
            p.set_fill_color(*((22,55,76) if not j else (232,244,243) if j%2 else (245,248,250)))
            if not j:p.set_text_color(255)
            for m,c in enumerate(cells):
                width=w if not m else (168-w)/(len(cells)-1)
                p.set_font('Helvetica','' if j else 'B',9)
                assert p.get_string_width(c)<width-1,c
                p.cell(width,6.4,c,align='R' if m else 'L',fill=True)
            p.ln(6.4)
            j+=1
        else:
            j=0
            small=line.startswith('[')
            p.set_font('Times','',9.7 if small else 11.3)
            p.multi_cell(168,4.3 if small else 5.25,line,align='L' if small else 'J')
            p.ln(1 if small else 2)
    print(i,p.y)
    assert p.y<279
# Render the last appendix from the individual measurement windows.
import json
runs = [json.loads(Path(f"research/rtx3050a/{n}.json").read_text())
        for n in ("mobile","resnet","vit")]
pairs = [r["rows"] for r in runs]
names = ["MobileNetV3-Small", "ResNet-18", "ViT-B/16"]
ink=(22,45,63)
teal=(0,115,106)
blue=(56,88,165)
def label(x,y,s,size=10,color=ink,bold=False):
    p.set_text_color(*color)
    p.set_font("Helvetica","B" if bold else "",size)
    assert x+p.get_string_width(s)<191,s
    p.text(x,y,s)
p.add_page()
label(21,36,"Appendix D. Energy and latency",21,ink,True)
label(21,46,"RTX 3050 A Laptop GPU   /   PyTorch vision inference   /   Batch size 1",10,teal,True)
label(21,61,"Board energy per inference (mJ)",13,ink,True)
label(21,69,"Dots mark the median. Lines span the lowest and highest of three windows.",10)
for i in range(6):
    x=76+i*18
    p.set_draw_color(218,226,232)
    p.set_line_width(.25)
    p.line(x,77,x,142)
    label(x-2,148,str(i*180),8)
for i,pair in enumerate(pairs):
    y=82+i*23
    label(21,y+5,names[i],9,ink,True)
    for j,r in enumerate(pair):
        yy=y+j*8
        c=[blue,teal][j]
        vals=[76+t["energy_mj"]/10 for t in r["energy_trials"]]
        mid=76+r["energy_mj"]/10
        label(58,yy+1,"FP16" if j else "FP32",9,c,True)
        p.set_draw_color(*c)
        p.set_fill_color(*c)
        p.set_line_width(.85)
        p.line(min(vals),yy,max(vals),yy)
        for v in [min(vals),max(vals)]:p.line(v,yy-1,v,yy+1)
        p.ellipse(mid-1.25,yy-1.25,2.5,2.5,style="F")
        label(171,yy+1,f'{r["energy_mj"]:.2f}',9,c,True)
label(21,165,"Change from FP32 to FP16 (%)",13,ink,True)
label(21,173,"Each row compares the same architecture. Negative values indicate a reduction.",10)
label(67,186,"Board energy",9,teal,True)
label(129,186,"Median latency",9,blue,True)
for i,pair in enumerate(pairs):
    y=195+i*13
    label(21,y+3,names[i],9,ink,True)
    for j,k in enumerate(["energy_mj","p50_ms"]):
        change=100*(pair[1][k]/pair[0][k]-1)
        c=[teal,blue][j]
        p.set_fill_color(*c)
        p.rect(119+min(change,0),y,abs(change),4,style="F")
        label(58 if j==0 else 166,y+3,f"{change:+.1f}%",9,c,True)
p.set_draw_color(*ink)
p.set_line_width(.35)
p.line(119,190,119,229)
label(116,234,"0%",8)
label(21,247,"Why the two measures can move in opposite directions",11,teal,True)
p.set_xy(21,251)
p.set_text_color(*ink)
p.set_font("Times","",11)
p.multi_cell(168,5,"A longer call can consume less energy if average power falls enough. Timing and energy came from separate loops, so the median timings cannot reconstruct power. These ranges describe one session and do not measure uncertainty across laptops or days.")
assert p.y<279
p.output('research/EdgeForge-Study.pdf')
