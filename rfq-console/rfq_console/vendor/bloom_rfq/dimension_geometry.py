"""Read dimension glyphs, including raised/lowered CAD fractions.

Preserves callouts as callouts: does not infer overall sizes from their order.
"""
import math
import re
from collections import defaultdict

def dimension_callouts(page):
    groups=defaultdict(list)
    for c in page.dedupe_chars().chars:
        if not re.fullmatch(r'[0-9\s.\-\'"’“”Øø/]',c['text']):
            continue
        a,b,_,_,x,y=c['matrix']
        angle=round(math.degrees(math.atan2(b,a))) % 360
        if angle not in (0,90,180,270):
            continue
        theta=math.radians(angle);co,si=math.cos(theta),math.sin(theta)
        groups[angle].append(dict(c=c,u=x*co+y*si,v=-x*si+y*co,
            h=max(c['x1']-c['x0'],c['bottom']-c['top'])))
    result=[]
    for glyphs in groups.values():
        components=[]
        for g in sorted(glyphs,key=lambda q:q['u']):
            related=[]
            for i,comp in enumerate(components):
                if any(abs(g['v']-q['v'])<max(g['h'],q['h'])*.85 and
                       0<=g['u']-q['u']<max(g['h'],q['h'])*1.25 for q in comp):
                    related.append(i)
            joined=[g]
            for i in reversed(related):joined.extend(components.pop(i))
            components.append(joined)
        for comp in components:
            comp.sort(key=lambda g:g['u'])
            quote=next((g for g in reversed(comp) if g['c']['text'] in ('"','”')),None)
            if quote is None:continue
            baseline=quote['v'];size=quote['h'];parts=[];raised=False
            for g in comp:
                t=g['c']['text'].replace('’',"'").replace('”','"')
                offset=g['v']-baseline
                if t.isdigit() and offset>size*.2:
                    if not raised:parts.append(' ')
                    parts.append(t);raised=True
                elif t.isdigit() and offset < -size*.2 and raised:
                    parts.extend(['/',t]);raised=False
                else:parts.append(t)
            value=''.join(parts).strip()
            if not re.fullmatch(r"[Øø]?(?:\d+'-?)?\d+(?:\s+\d+/\d+|/\d+)?\"",value):continue
            bbox=(min(g['c']['x0'] for g in comp),min(g['c']['top'] for g in comp),max(g['c']['x1'] for g in comp),max(g['c']['bottom'] for g in comp))
            # Scale annotations are not product dimensions.
            nearby=page.crop((max(0,bbox[0]-75),max(0,bbox[1]-4),min(page.width,bbox[2]+75),min(page.height,bbox[3]+4))).extract_text() or ''
            if re.search(r'(?i)\bSCALE\b|=',nearby):continue
            if any(x['text']==value for x in result):continue
            result.append({'text':value,'bbox':bbox})
    return result
