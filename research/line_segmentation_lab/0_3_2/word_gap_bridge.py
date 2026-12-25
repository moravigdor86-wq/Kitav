#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conservative bridge between RTL word fragments using local path continuation."""
from __future__ import annotations
from typing import Any
import math
from sequence_core import local_predict

def _score(right,left,glyph_h,max_gap_ratio=8.0):
    if len(right)<4 or len(left)<4:return None
    r=sorted(right,key=lambda n:float(n['x']),reverse=True)
    l=sorted(left,key=lambda n:float(n['x']),reverse=True)
    dx=float(r[-1]['x'])-float(l[0]['x'])
    if dx<=0:return None
    gap=min(float(n['bbox'][0]) for n in r)-max(float(n['bbox'][2]) for n in l)
    ratio=max(0,gap/max(1,glyph_h))
    if ratio<2.6 or ratio>max_gap_ratio:return None
    xm=(float(r[-1]['x'])+float(l[0]['x']))*.5
    pr=local_predict(r[-min(6,len(r)):],xm); pl=local_predict(l[:min(6,len(l))],xm)
    if pr is None or pl is None:return None
    yr,sr=pr; yl,sl=pl; ds=abs(sr-sl)
    if ds>.24:return None
    dn=abs(yr-yl)/math.sqrt(1+((sr+sl)*.5)**2)
    if dn>glyph_h*.48:return None
    score=dn/glyph_h*.8+ds*.9+max(0,ratio-4)*.08
    return {'score':score,'gap_px':gap,'gap_ratio':ratio,'normal_delta_px':dn,'slope_delta':ds}

def bridge_word_gap_fragments(groups:list[list[dict[str,Any]]],glyph_h:float,score_margin:float=.18):
    work=[sorted(g,key=lambda n:float(n['x']),reverse=True) for g in groups if len(g)>=4]
    proposals=[]
    for i,r in enumerate(work):
        for j,l in enumerate(work):
            if i==j or float(r[-1]['x'])<=float(l[0]['x']):continue
            q=_score(r,l,glyph_h)
            if q is not None:proposals.append((q['score'],i,j,q))
    proposals.sort(key=lambda p:(p[0],p[1],p[2]))
    ri={};li={}
    for p in proposals:ri.setdefault(p[1],[]).append(p);li.setdefault(p[2],[]).append(p)
    selected=[];amb=[]
    for p in proposals:
        s,i,j,q=p; a=ri[i];b=li[j]
        ar=a[1][0]-s if len(a)>1 else float('inf')
        br=b[1][0]-s if len(b)>1 else float('inf')
        if a[0] is p and b[0] is p and ar>=score_margin and br>=score_margin:selected.append(p)
        elif min(ar,br)<score_margin:amb.append({'right_group':i,'left_group':j,**q})
    used=set();merged=[];joins=[]
    for s,i,j,q in selected:
        if i in used or j in used:amb.append({'right_group':i,'left_group':j,**q});continue
        merged.append(sorted(work[i]+work[j],key=lambda n:float(n['x']),reverse=True))
        used.update((i,j));joins.append({'right_group':i,'left_group':j,**{k:round(v,4) for k,v in q.items()}})
    for i,g in enumerate(work):
        if i not in used:merged.append(g)
    merged.sort(key=lambda g:-float(g[0]['x']))
    return merged,{'joins':joins,'ambiguous_proposals':amb,'input_groups':len(work),'output_groups':len(merged)}
