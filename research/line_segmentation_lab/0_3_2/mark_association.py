#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conservative association of detached marks to a unique nearby glyph."""
from __future__ import annotations
from typing import Any

def associate_detached_marks(components:list[dict[str,Any]],glyph_h:float,ambiguity_margin:float=0.18):
    gh=max(2.0,float(glyph_h)); marks=[]; bases=[]
    for c in components:
        x0,y0,x1,y1=map(float,c['bbox']); w=max(1,x1-x0); h=max(1,y1-y0)
        area=max(1,float(c.get('area',w*h)))
        small=h<=gh*.48 and w<=gh*.82 and area<=gh*gh*.24
        (marks if small else bases).append((c,(x0,y0,x1,y1),w,h,area))
    attached={int(b[0]['shape_id']):[] for b in bases}; decisions=[]; ambiguous=[]
    for mark,mb,mw,mh,ma in marks:
        x0,y0,x1,y1=mb; mx,my=(x0+x1)*.5,(y0+y1)*.5; ranked=[]
        for base,bb,bw,bh,ba in bases:
            bx0,by0,bx1,by1=bb; cx,cy=(bx0+bx1)*.5,(by0+by1)*.5
            overlap=max(0,min(x1,bx1)-max(x0,bx0))/max(1,min(mw,bw))
            dx,dy=abs(mx-cx),abs(my-cy)
            if not (overlap>=.16 or dx<=min(gh*.48,bw*.58)):continue
            if not (gh*.18<=dy<=gh*1.30):continue
            score=.58*dx/max(1,min(gh*.70,bw*.72))+.42*abs(dy/gh-.62)-.12*min(1,overlap)
            ranked.append((float(score),int(base['shape_id']),overlap,dx,dy))
        ranked.sort()
        sid=int(mark['shape_id'])
        if not ranked:
            ambiguous.append(sid); decisions.append({'shape_id':sid,'status':'unassigned_ambiguous','reason':'no_plausible_parent'});continue
        best=ranked[0]; second=ranked[1][0] if len(ranked)>1 else float('inf')
        if best[0]>.72 or second-best[0]<ambiguity_margin:
            ambiguous.append(sid); decisions.append({'shape_id':sid,'status':'unassigned_ambiguous','reason':'competing_parent_candidates'});continue
        attached[best[1]].append(sid)
        decisions.append({'shape_id':sid,'status':'attached','parent_shape_id':best[1],'score':round(best[0],4)})
    return {'base_components':[int(b[0]['shape_id']) for b in bases],
            'attached_marks':{str(k):v for k,v in attached.items() if v},
            'ambiguous_mark_ids':ambiguous,'decisions':decisions,
            'automatic_delete_ids':[],
            'policy':'Attach only when one parent wins clearly; otherwise preserve for review.'}
