#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conservatively detect ink bridges that physically touch two recovered row paths."""
from __future__ import annotations
import cv2
import numpy as np


def detect_inter_row_connectors(mask, bbox, ridge_paths, glyph_h: float,
                                core_half_height_ratio: float = 0.58,
                                dilation_px: int = 3,
                                min_residual_area: int | None = None):
    """Find residual ink components touching two or more distinct row-core masks.

    The row cores are built from recovered ridge paths. Residual ink is never
    removed. A residual connected component touching multiple rows is labeled
    as an inter-row connector and requires review. Residual ink touching one
    row is retained as possible ascender/descender; ink touching none is an
    unassigned mark/noise candidate.
    """
    x0,y0,x1,y1=map(int,bbox);roi=(np.asarray(mask)[y0:y1,x0:x1]>0).astype(np.uint8)
    if roi.size==0 or len(ridge_paths)<2:
        return {'connectors':[],'unassigned_residuals':[],'review_required':False,
                'reason':'insufficient_paths_or_empty_roi'}
    h,w=roi.shape;gh=max(4.0,float(glyph_h));cores=[]
    for path in ridge_paths:
        core=np.zeros_like(roi)
        for sample in path:
            sx0=max(x0,int(sample['x0']));sx1=min(x1,int(sample['x1']))
            cy=float(sample['center_y'])-y0
            if sx1<=sx0:continue
            ya=max(0,int(round(cy-gh*core_half_height_ratio)))
            yb=min(h,int(round(cy+gh*core_half_height_ratio))+1)
            if yb>ya:core[ya:yb,sx0-x0:sx1-x0]=1
        cores.append(core)
    union=np.maximum.reduce(cores)
    residual=(roi>0)&(union==0)
    count,labels,stats,centroids=cv2.connectedComponentsWithStats(residual.astype(np.uint8),8)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*bdilation_px+1,2**bdilation_px+1))
    expanded=[cv2.dilate(c,kernel) for c in cores]
    min_area=max(2,int(min_residual_area if min_residual_area is not None else gh*.20))
    connectors=[];unassigned=[]
    for cid in range(1,count):
        rx,ry,rw,rh,area=[int(v) for v in stats[cid]]
        if area<min_area:continue
        comp=(labels==cid).astype(np.uint8)
        touches=[i for i,core in enumerate(expanded) if np.any((comp>0)&(core>0))]
        item={'bbox':[x0+rx,y0+ry,x0+rx+rw,y0+ry+rh], 'area':area,
              'touches_track_ids':touches,'review_required':True}
        if len(touches)>=2:
            item.update({'kind':'inter_row_connector','reason':'residual_ink_touches_multiple_row_cores'})
            connectors.append(item)
        elif len(touches)==0:
            item.update({'kind':'unassigned_mark_or_noise','reason':'residual_ink_does_not_touch_a_row_core'})
            unassigned.append(item)
        # One-row residuals remain part of the row; possible ascenders/descenders.
    return {'connectors':connectors,'unassigned_residuals':unassigned,
            'review_required':bool(connectors or unassigned),
            'row_core_count':len(cores),'residual_component_count':count-1,
            'policy':'Never delete residual ink. A connector touching multiple row cores is preserved and sent for review.'}
