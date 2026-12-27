#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Small RTL path core used by KITAV Lab 0.3.2; research-only."""
from __future__ import annotations
import math
from typing import Any
import numpy as np

def local_predict(path:list[dict[str,Any]],x:float,max_neighbours:int=7):
    if len(path)<2:return None
    near=sorted(path,key=lambda n:abs(float(n['x'])-x))[:min(max_neighbours,len(path))]
    xs=np.asarray([float(n['x'])-x for n in near]); ys=np.asarray([float(n['y']) for n in near])
    degree=min(2,len(near)-1)
    try:
        c=np.polyfit(xs,ys,degree)
        return float(np.polyval(c,0.0)),float(c[-2]) if degree>=1 else 0.0
    except (ValueError,np.linalg.LinAlgError,FloatingPointError):return None

def extract_dp_paths(nodes:list[dict[str,Any]],glyph_h:int,max_paths:int=80):
    import sys
    from pathlib import Path

    shared_research_dir = str(Path(__file__).resolve().parents[1])
    if shared_research_dir not in sys.path:
        sys.path.insert(0, shared_research_dir)
    from component_grouping import _best_rtl_sequence
    ordered=sorted(nodes,key=lambda n:float(n['x']),reverse=True)
    remaining={int(n['shape_id']) for n in ordered}; groups=[]; edges=states=0
    while len(remaining)>=3 and len(groups)<max_paths:
        current=[n for n in ordered if int(n['shape_id']) in remaining]
        indexes,score,diag=_best_rtl_sequence(current,glyph_h,[])
        edges+=int(diag.get('edges_tested',0)); states+=int(diag.get('states',0))
        if len(indexes)<3:break
        chosen=sorted([current[i] for i in indexes],key=lambda n:float(n['x']),reverse=True)
        if float(chosen[0]['x'])-float(chosen[-1]['x'])<glyph_h*5:break
        groups.append(chosen); remaining.difference_update(int(n['shape_id']) for n in chosen)
    return groups,{'paths':len(groups),'leftover_nodes':len(remaining),'candidate_edges_tested':edges,'dp_states':states}

def _clearance(a,b,glyph_h):
    if len(a)<4 or len(b)<4:return None
    xr=min(max(float(n['x']) for n in a),max(float(n['x']) for n in b))
    xl=max(min(float(n['x']) for n in a),min(float(n['x']) for n in b))
    if xr<=xl:return None
    xs=np.linspace(xl,xr,max(20,int((xr-xl)/max(3,glyph_h*.18))))
    samples=[]
    for x in xs:
        pa=local_predict(a,float(x)); pb=local_predict(b,float(x))
        if pa is None or pb is None:continue
        ya,sa=pa; yb,sb=pb
        samples.append((float(x),(yb-ya)/math.sqrt(1+((sa+sb)*.5)**2)))
    if len(samples)<5:return None
    return {'minimum_normal_clearance_px':float(min(abs(y) for _,y in samples)),
            'sign_flip':any(samples[i-1][1]*samples[i][1]<0 for i in range(1,len(samples))),
            'x_overlap':[xl,xr]}

def _unstable(path,glyph_h):
    p=sorted(path,key=lambda n:float(n['x']),reverse=True)
    if len(p)<5:return False
    xs=np.asarray([float(n['x']) for n in p]); ys=np.asarray([float(n['y']) for n in p])
    dx=np.diff(xs); valid=np.abs(dx)>=max(1,glyph_h*.25)
    sl=np.diff(ys)[valid]/dx[valid]
    if sl.size<3:return False
    turns=np.abs(np.diff(sl)); step=float(np.median(np.abs(dx[valid])))
    threshold=max(.24,.60*glyph_h/max(1,step))
    return int(np.sum(turns>=threshold))>=2 or float(np.max(turns))>=.62

def flag_path_conflicts(groups:list[list[dict[str,Any]]],glyph_h:float,clearance_ratio:float=0.65):
    review=set(); conflicts=[]
    for i,g in enumerate(groups):
        if _unstable(g,glyph_h):
            review.add(i); conflicts.append({'groups':[i],'kind':'alternating_local_direction'})
    for i in range(len(groups)):
        for j in range(i+1,len(groups)):
            m=_clearance(groups[i],groups[j],glyph_h)
            if m and (m['sign_flip'] or m['minimum_normal_clearance_px']<glyph_h*clearance_ratio):
                review.update((i,j)); conflicts.append({'groups':[i,j],'kind':'near_or_crossing_tracks',**m})
    return review,conflicts

def segment_nodes_confidence_aware(nodes:list[dict[str,Any]],glyph_h:int,min_group_nodes:int=5):
    groups,diag=extract_dp_paths(nodes,glyph_h)
    short=[g for g in groups if len(g)<min_group_nodes]
    groups=[g for g in groups if len(g)>=min_group_nodes]
    review,conflicts=flag_path_conflicts(groups,glyph_h)
    entries=[]
    for i,g in enumerate(groups):
        entries.append({'group_id':i,'shape_ids':[int(n['shape_id']) for n in g],'nodes':g,
                        'review_required':i in review,
                        'review_reason':'near_or_crossing_path' if i in review else None})
    for g in short:
        entries.append({'group_id':len(entries),'shape_ids':[int(n['shape_id']) for n in g],
                        'nodes':g,'review_required':True,'review_reason':'short_fragment'})
    return entries,{'extraction':diag,'path_conflicts':conflicts,
                    'review_groups':sum(e['review_required'] for e in entries)}
