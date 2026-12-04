"""Stack the X11 setup figure above the results figure into one image.

    python midi_adapter/combine_x11_figures.py SETUP.png RESULTS.png OUT_PREFIX
"""
import sys
from PIL import Image

top, bot, out = Image.open(sys.argv[1]).convert('RGB'), Image.open(sys.argv[2]).convert('RGB'), sys.argv[3]
w = max(top.width, bot.width)
scale = lambda im: im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
top, bot = scale(top), scale(bot)
gap = 60
canvas = Image.new('RGB', (w, top.height + gap + bot.height), 'white')
canvas.paste(top, (0, 0))
canvas.paste(bot, (0, top.height + gap))
canvas.save(out + '.png', dpi=(200, 200))
canvas.save(out + '.pdf', resolution=200)
print('ok', canvas.size)
