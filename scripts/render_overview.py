"""Create a labeled comparison from the validated GIFs, without changing them."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def font(size):
    for path in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf','/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'):
        if Path(path).exists():
            return ImageFont.truetype(path,size)
    return ImageFont.load_default(size=size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=Path('examples/validated'))
    parser.add_argument('--output',type=Path,default=Path('examples/overview.png'))
    args = parser.parse_args()
    canvas = Image.new('RGB',(1800,1440),'#101923')
    draw = ImageDraw.Draw(canvas)
    draw.text((44,27),'GLOWFLAKE  /  FIRST RELIEF VALIDATION',font=font(35),fill='#edf5fc')
    draw.text((44,79),'Static height maps · 100 mm diameter · 0.05 mm/pixel · synthetic material profiles',font=font(22),fill='#a6bacd')
    cases = [
        ('seed-7-log','Seed 7','Logarithmic response'),
        ('seed-42-log','Seed 42','Logarithmic response'),
        ('seed-93-log','Seed 93','Logarithmic response'),
        ('seed-42-log','Same target · logarithmic','0.80 mm structural floor'),
        ('seed-42-linear','Same target · linear','Different response, different heights'),
        ('seed-42-backed','Seed 42 · shrink-wrap backing','0.44 mm sheet · 3 mm wrap · 0.6 mm margin'),
    ]
    for index,(name,title,subtitle) in enumerate(cases):
        x,y = 30+(index%3)*590,132+(index//3)*592
        draw.rounded_rectangle((x,y,x+565,y+570),radius=14,fill='#192534',outline='#2c3e50',width=2)
        draw.text((x+20,y+16),title,font=font(24),fill='#f0f5fa')
        draw.text((x+20,y+51),subtitle,font=font(17),fill='#adc0d2')
        with Image.open(args.input/name/'relief.gif') as im:
            snowflake = im.convert('RGBA')
        snowflake.thumbnail((508,470),Image.Resampling.NEAREST)
        canvas.paste(snowflake,(x+(565-snowflake.width)//2,y+83+(470-snowflake.height)//2),snowflake)
    draw.text((44,1343),'Shared grayscale = total material height. Blue background = absent material.',font=font(22),fill='#d4e3f0')
    draw.text((44,1383),'GIF indices and exact layer heights are preserved in each relief.json; this sheet is a viewing aid.',font=font(19),fill='#a6bacd')
    for i in range(300):
        gray = round(i/299*255)
        draw.line((1440+i,1345,1440+i,1367),fill=(gray,gray,gray))
    draw.text((1440,1375),'0',font=font(18),fill='#a6bacd')
    draw.text((1675,1375),'3 mm',font=font(18),fill='#a6bacd')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(args.output)


if __name__ == '__main__':
    main()
