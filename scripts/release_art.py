"""Generate the original Polystat wordmark, badges and two worked examples offline.

Run from a source checkout with Pillow, fontTools and Matplotlib. The wordmark is
drawn from paths. Small labels use the DejaVu fonts distributed with Matplotlib.
Each animation has a complete static equivalent and stops on the base case.
"""
import math
from pathlib import Path
import re
from functools import lru_cache

from fontTools.pens.basePen import BasePen
from fontTools.svgLib.path import parse_path
import matplotlib
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "brand"
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
INK = "#101E42"
BLUE = "#2952EE"
TEAL = "#00BBA7"
VIOLET = "#6C4DF4"
WHITE = "#FFFFFF"

# A geometric wordmark. The lowercase letters share the same counters and terminals.
BOWL = "M 41 25 C 65 25 82 42 82 66 C 82 90 65 107 41 107 C 17 107 0 90 0 66 C 0 42 17 25 41 25Z"
COUNTER = "M41 42C27 42 19 52 19 66C19 80 27 90 41 90C55 90 63 80 63 66C63 52 55 42 41 42Z"
LETTERS = {
    "p": "M0 27H18V37C24 29 33 25 45 25C67 25 83 42 83 66C83 90 67 107 45 107C34 107 25 103 19 96V133H0Z"+COUNTER,
    "o": BOWL+COUNTER,
    "l": "M0 0H19V105H0Z",
    "y": "M0 27H21L43 82L63 27H83L51 110C44 128 35 135 18 135H10V118H17C26 118 30 115 33 107Z",
    "s": "M64 37L53 49C48 44 40 40 31 40C23 40 19 43 19 48C19 53 24 55 36 58C54 62 65 67 65 82C65 98 52 107 33 107C19 107 7 102 0 94L11 81C17 87 25 91 34 91C42 91 47 88 47 83C47 78 42 76 29 73C13 69 1 65 1 49C1 34 14 25 32 25C46 25 57 29 64 37Z",
    "t": "M13 6H32V27H53V43H32V77C32 86 36 89 44 89H53V105H41C22 105 13 96 13 78V43H0V27H13Z",
    "a": "M64 27H82V105H64V95C58 103 49 107 38 107C16 107 0 90 0 66C0 42 16 25 38 25C49 25 58 29 64 37Z"+COUNTER,
}
OFFSETS = [0,92,187,215,298,370,431,524]
BAR_COLORS = [INK, BLUE, VIOLET, TEAL]


class Outline(BasePen):
    """Sample smooth Bézier contours on a supersampled canvas."""

    def __init__(self):
        """Store each contour separately so letter counters can be painted white."""
        super().__init__(None)
        self.paths = []

    def _moveTo(self, point):
        """Start a new contour at the supplied SVG coordinates."""
        self.paths.append([point])

    def _lineTo(self, point):
        """Append a straight segment to the current contour."""
        self.paths[-1].append(point)

    def _curveToOne(self, a, b, c):
        """Sample the cubic segment with controls a and b and endpoint c."""
        start = self.paths[-1][-1]
        for i in range(1, 25):
            t = i/24
            self._lineTo(tuple((1-t)**3*x + 3*t*(1-t)**2*y + 3*t*t*(1-t)*z + t**3*w
                               for x,y,z,w in zip(start,a,b,c)))


def bars(phase):
    """Yield the two paths of each bar at a cycle fraction, or at rest for None."""
    for i, (top, cut, bottom) in enumerate([(55,86,134),(31,68,124),(7,75,105),(24,49,89)]):
        amount = 0. if phase is None else math.sin(phase*math.pi)**2*math.sin(phase*math.tau*2-i*1.1)
        top = round(top-13*amount,2)
        cut = round(cut-7*amount,2)
        bottom = round(bottom-5*amount,2)
        x = i*29
        # The upper and lower portions share a 12-unit diagonal cut.
        upper = f"M{x} {top+10}l21 -12v{cut-top-10}l-21 12Z"
        lower = f"M{x} {cut+11}l21 -12V{bottom-12}l-21 12Z"
        yield upper, BAR_COLORS[i]
        yield lower, BAR_COLORS[i]


def shape(draw, path, color, x, y, scale):
    """Draw the outer contour followed by any counter in the original negative space."""
    pen = Outline()
    parse_path(path, pen)
    for i, points in enumerate(pen.paths):
        draw.polygon([((u+x)*scale,(v+y)*scale) for u,v in points],fill=color if i==0 else WHITE)


def brand():
    """Export a scalable source logo and a lightweight, finite motion sequence for Markdown."""
    scale = 4
    canvas = Image.new("RGB",(816*scale,199*scale),WHITE)
    draw = ImageDraw.Draw(canvas)
    paths = []
    for glyph, dx in zip("polystat",OFFSETS):
        shape(draw,LETTERS[glyph],INK,191+dx,31,scale)
        paths.append(f'<path fill="{INK}" transform="translate({191+dx} 31)" d="{LETTERS[glyph]}"/>')
    for path,color in bars(None):
        paths.append(f'<path fill="{color}" transform="translate(48 30)" d="{path}"/>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 816 199" role="img" aria-labelledby="name">'
           '<title id="name">Polystat</title><rect width="816" height="199" fill="white"/>'
           + "".join(paths) + "</svg>")
    (OUT/"polystat.svg").write_text(svg,encoding="utf-8")
    frames = []
    base = canvas.resize((1632,398),Image.Resampling.LANCZOS)
    for i in range(57):
        icon = Image.new("RGB",(178*scale,199*scale),WHITE)
        for path,color in bars(i/56):
            shape(ImageDraw.Draw(icon),path,color,48,30,scale)
        frame = base.copy()
        frame.paste(icon.resize((356,398),Image.Resampling.LANCZOS))
        frames.append(frame)
    frames[0].save(OUT/"polystat.png", optimize=True)
    save_motion(frames, "polystat", [440]+[60]*55+[440])


def save_motion(frames, stem, durations):
    """Encode deltas against a shared palette to keep static lettering completely still."""
    samples = frames[::max(1,len(frames)//6)]
    sheet = Image.new("RGB",(frames[0].width,frames[0].height*len(samples)))
    for i,frame in enumerate(samples):
        sheet.paste(frame,(0,i*frame.height))
    palette = sheet.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [f.quantize(palette=palette,dither=Image.Dither.NONE) for f in frames]
    indexed[0].save(OUT/(stem+".gif"), save_all=True, append_images=indexed[1:],
                    duration=durations, disposal=1, optimize=True)


@lru_cache(maxsize=48)
def font(size, bold=False, mono=False):
    """Use the same installed font files across operating systems."""
    name = "DejaVuSans"+("Mono" if mono else "")+("-Bold" if bold else "")+".ttf"
    return ImageFont.truetype(str(FONTS/name),size)


def badges():
    """Read project metadata instead of inventing third-party build or coverage claims."""
    metadata = (ROOT/"pyproject.toml").read_text("utf-8")
    version = re.search(r'^version = "([^"]+)"', metadata, re.M)[1]
    python = re.search(r'^requires-python = ">=([^"]+)"', metadata, re.M)[1]
    for key,label,value,color in [
        ("release","release","v"+version,BLUE),
        ("python","Python",python+"+","#007B70"),
        ("execution","execution","eager + lazy","#6042CF"),
        ("notebooks","notebooks","Jupyter","#AE4F14"),
    ]:
        face=font(36,True)
        a,b = [round(face.getlength(t))+58 for t in (label,value)]
        image = Image.new("RGBA",(a+b,76))
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((0,0,a+b-1,75),14,INK)
        draw.rounded_rectangle((a,0,a+b-1,75),14,color)
        draw.rectangle((a,0,a+16,75),color)
        for pos,text in [(a/2,label),(a+b/2,value)]:
            draw.text((pos,36),text,WHITE,face,anchor="mm")
        image.resize((round((a+b)/3),25),Image.Resampling.LANCZOS).save(OUT/(key+".png"))


def _frame(t):
    """Trace a change in default probability through a fixed LGD and EAD, then return to baseline."""
    width, height = 1440, 596
    bg, line = "#101E42", "#36476A"
    image = Image.new("RGB",(width,height),WHITE)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0,0,width-1,height-1),34,bg)
    lavender, mint, sky = "#B7ADFF", "#3AE0C7", "#81BBFF"
    muted = "#C4D1EB"
    change = .5-.5*math.cos(math.tau*min(1,max(0,(t-.09)/.82)))
    probability = round(2+2*change,2)
    amount = round(probability*400)
    def point(row,x):
        """Project one of the three inputs along the curve to the multiplication sign."""
        return 490+300*x, 298+(row-1)*178*(1-x*x*(3-2*x))

    for row, color in enumerate([mint,sky,lavender]):
        points = [point(row,i/100) for i in range(101)]
        draw.line(points,fill=line,width=4)
        for i in range(1,100):
            if (i/100 - 2*t) % 1 < .17:
                draw.line(points[i-1:i+1],fill=color,width=5)
        for x,y in [points[0],point(row,(t*2+.17)%1)]:
            draw.ellipse((x-8,y-8,x+8,y+8),fill=color)
    draw.ellipse((741,249,839,347),bg,line,3)
    draw.ellipse((754,262,826,334),mint)
    for sign in (-1,1):
        draw.line((776,298-14*sign,804,298+14*sign),bg,6)
    for i,(tag,value,label,color) in enumerate([
        ("PD", f"{probability:.2f}%", "Probability of default", mint),
        ("LGD", "40%", "Loss given default", sky),
        ("EAD", "€100,000", "Exposure at default",lavender)
    ]):
        y=120+178*i
        draw.text((64,y-46),tag,fill=color,font=font(33,True,True),anchor="lm")
        draw.text((444,y-46),value,fill=WHITE,font=font(44,True),anchor="rm")
        draw.text((64,y+12),label,fill=muted,font=font(29),anchor="lm")
        if i < 2:
            draw.line((64,y+64,444,y+64),fill=line,width=2)
    draw.text((886,78),"Expected loss",fill=mint,font=font(39,True),anchor="lm")
    draw.text((880,179),f"€{amount:,}",fill=WHITE,font=font(106,True),anchor="lm")
    draw.text((886,271),"PD × LGD × EAD",fill=muted,font=font(30,False,True),anchor="lm")
    x0,y0,x1,y1 = 891,481,1353,335
    draw.polygon([(x0,y0),(x1,y1),(x1,y0)],fill="#143659")
    for j in range(6):
        x=x0+(x1-x0)*j/5
        draw.line((x,y1,x,y0),fill="#2D4063",width=2)
    draw.line((x0,y0,x1,y0),line,3)
    draw.line((x0,y0,x1,y1),mint,5)
    x=round(x0+(x1-x0)*probability/5)
    y=round(y0+(y1-y0)*probability/5)
    for i in range(y+10,y0,12):
        draw.line((x,i,x,min(i+5,y0)),fill=mint,width=3)
    draw.ellipse((x-16,y-16,x+16,y+16),fill=bg,outline=mint,width=4)
    draw.ellipse((x-7,y-7,x+7,y+7),fill=WHITE)
    for xx,label,align in [(x0,"0%","lm"),((x0+x1)/2,"PD","mm"),(x1,"5%","rm")]:
        draw.text((xx,523),label,fill=muted,font=font(27,True),anchor=align)
    return image


def diagram():
    """Publish a complete first frame and a finite animation under five seconds."""
    frames = [_frame(i/58) for i in range(59)]
    frames[0].save(OUT/"expected-loss.png",optimize=True)
    save_motion(frames,"expected-loss",[70]*29+[600]+[70]*29)


def validation():
    """Visualize actual cohort sizes, utilization, predicted PD and held-out ROC from the guide."""
    import numpy as np
    from sklearn.metrics import roc_curve, roc_auc_score
    import polystat as ps

    data = ps.credit_risk_demo(random_state=102)
    train = data.loc[data.year < 2022]
    calibration = data.loc[data.year == 2022]
    holdout = data.loc[data.year == 2023]
    model = ps.CreditRiskModel(
        features={"pd":["segment","usage","overdue"],"lgd":["coverage","overdue"],
                  "ccf":["usage","overdue"]},
        default_col="default",lgd_col="lgd",ead_col="ead",drawn_col="drawn",limit_col="limit",
    ).fit(train).calibrate_pd(calibration)
    scores = model.predict(holdout)["pd"]
    fitted = model.predict(calibration)["pd"]
    auc = roc_auc_score(holdout.default, scores)
    fp, tp, _ = roc_curve(holdout.default, scores)
    hist = np.histogram(train.usage, bins=14, range=(0.,1.))[0]
    years = ["2018–21","2022","2023"]
    labels = ["Fit","Calibrate","Validate"]
    caption = ["Credit utilization",f"Mean PD   {fitted.mean():.1%}",f"ROC AUC   {auc:.3f}"]
    palette = [BLUE,"#6952DB","#008575"]
    muted = "#4B6082"

    def stage(t):
        """One ordered pass through three distinct cohorts with no changes to the estimates."""
        image = Image.new("RGB",(1440,480),WHITE)
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((0,0,1439,479),34,"#F2F6FC")
        for i,(name,year,cohort,color) in enumerate(zip(labels,years,(train,calibration,holdout),palette)):
            x = 56+476*i
            progress = max(0., min(1.,3*t-i))
            active = 0 < progress < 1
            draw.text((x,62),year,font=font(31,True),fill=color,anchor="lm")
            draw.text((x,127),name,font=font(50,True),fill=INK,anchor="lm")
            draw.text((x,185),f"{len(cohort):,} loans",font=font(32),fill=muted,anchor="lm")
            draw.text((x,420),caption[i],font=font(30,True),fill=INK,anchor="lm")
            if i<2:
                draw.line((x+180,62,x+424,62),fill="#C2CFE7",width=4)
                draw.line((x+410,50,x+425,62,x+410,74),fill="#7E93B7",width=5)
                if active:
                    u=x+180+244*progress
                    draw.ellipse((u-9,53,u+9,71),fill=color)
            if i==0:
                for j,count in enumerate(hist):
                    u=x+24*j
                    h=int(count/hist.max()*118)
                    draw.rounded_rectangle((u,359-h,u+17,359),4,fill="#A0B7FF" if j/len(hist)>progress and active else color)
            elif i==1:
                for j,(amount,tag) in enumerate([(fitted.mean(),"PD"),(calibration.default.mean(),"Actual")]):
                    y=268+65*j
                    draw.text((x,y),tag,font=font(26,True),fill=muted,anchor="lm")
                    draw.rounded_rectangle((x+114,y-10,x+335,y+10),10,"#D8E0F3")
                    u=x+114+round(221*amount/.12)
                    draw.rounded_rectangle((x+114,y-10,u,y+10),10,color if j==0 else INK)
                    if active:
                        u=x+114+(u-x-114)*progress
                        draw.ellipse((u-6,y-6,u+6,y+6),fill=WHITE)
            else:
                draw.line((x,233,x,359,x+337,359),fill="#BBCBE0",width=3)
                for k in range(20):
                    draw.line((x+16.8*k,359-6.3*k,x+16.8*k+7,359-6.3*k-3),fill="#9BAEC8",width=3)
                points = [(x+336*u,359-126*v) for u,v in zip(fp,tp)]
                draw.line(points,fill=color,width=6,joint="curve")
                if active:
                    u,v=points[int(progress*(len(points)-1))]
                    draw.ellipse((u-12,v-12,u+12,v+12),fill=WHITE,outline=color,width=5)
        return image

    frames=[stage(i/60) for i in range(61)]
    frames[0].save(OUT/"validation.png",optimize=True)
    save_motion(frames,"validation",[300]+[70]*59+[300])
    print(f"Calibration PD {fitted.mean():.3%}, observed {calibration.default.mean():.3%}, holdout AUC {auc:.6f}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    brand()
    badges()
    diagram()
    validation()
