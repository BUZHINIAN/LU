from pathlib import Path
from docx import Document
from reportlab.pdfgen import canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.colors import HexColor
from PIL import Image
import hashlib,csv
A=Path(__file__).resolve().parent.parent
A=A/'SAW-PRNet'
(A/'notes').mkdir(exist_ok=True)
d=Document(next(A.glob('硅基*.docx')))
for name,file in [('cn','simsun.ttc'),('tn','times.ttf')]:
 pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+file,subfontIndex=0))
out=A/'激光超声测厚_误差分析组图册.pdf'
c=canvas.Canvas(str(out),pagesize=(810,660))
c.setTitle('硅基铝膜激光超声无损测厚研究')
def draw(x,y,s,sz):
 for char in s:
  font='tn' if ord(char)<256 else 'cn'
  c.setFont(font,sz);c.drawString(x,y,char)
  x+=pdfmetrics.stringWidth(char,font,sz)
rows=[];ps=d.paragraphs
for i,p in enumerate(ps):
 if p.style.name!='Figure Caption':continue
 tag=p.text.split()[0];num=tag[1:].replace('.','_')
 f=A/'figures'/('Fig'+num+'.png')
 if not f.exists():
  assert num in ['1_1','1_2','1_3','1_4']
  continue
 data=d.part.related_parts[ps[i-1]._p.xpath('.//a:blip/@r:embed')[0]].blob
 assert data==f.read_bytes(),tag
 rows.append([tag,p.text[len(tag)+1:],f.name,hashlib.sha256(data).hexdigest()])
 c.bookmarkPage(num);c.addOutlineEntry(p.text,num)
 c.setFillColor(HexColor('#173b55'));draw(32,618,p.text,19)
 c.setFillColor(HexColor('#556575'));c.setFont('tn',13);c.drawRightString(780,619,f'{len(rows):02d}  /  33')
 c.setStrokeColor(HexColor('#a8bdca'));c.line(32,604,778,604)
 with Image.open(f) as im:w,h=im.size
 scale=min(758/w,566/h)
 c.drawImage(str(f),405-scale*w/2,305-scale*h/2,width=w*scale,height=h*scale)
 c.showPage()
assert len(rows)==33
c.save()
with (A/'notes/图件索引.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['图号','图题','figures目录文件名','正文嵌图SHA256']);w.writerows(rows)
from pypdf import PdfReader
assert len(PdfReader(str(out)).pages)==33
print(out,out.stat().st_size)
