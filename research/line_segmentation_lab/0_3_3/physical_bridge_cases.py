#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synthetic cases for physically touching handwritten rows."""
import cv2
import numpy as np

def make_physically_touched_rows_mask(bridge=True,glyph_h=24):
    mask=np.zeros((430,1200),dtype=np.uint8);rows=[];xs=[1080-i*62 for i in range(15)]
    for base in (140,238):
        row=[]
        for k,x in enumerate(xs):
            y=int(base+.045*(1080-x));cv2.ellipse(mask,(x,y),(12,15),0,15,340,255,3,cv2.LINE_AA)
            if k<14:
                nx=xs[k+1];ny=int(base+.045*(1080-nx))
                cv2.line(mask,(x-10,y+1),(nx+10,ny+1),255,3,cv2.LINE_AA)
            row.append((x,y))
        rows.append(row)
    if bridge:
        x=650;y1=int(140+.045*(1080-x));y2=int(238+.045*(1080-x))
        cv2.line(mask,(x,y1-2),(x,y2+2),255,3,cv2.LINE_AA)
    return {'mask':mask,'rows':rows,'glyph_h':glyph_h,'connected_bridge':bridge}

def make_single_line_ascenders_mask(glyph_h=24):
    mask=np.zeros((300,1200),dtype=np.uint8);xs=[1080-i*62 for i in range(15)]
    for k,x in enumerate(xs):
        y=int(150+.035*(1080-x))
        cv2.ellipse(mask,(x,y),(12,15),0,15,340,255,3,cv2.LINE_AA)
        if k<14:
            nx=xs[k+1];ny=int(150+.035*(1080-nx))
            cv2.line(mask,(x-10,y+1),(nx+10,ny+1),255,3,cv2.LINE_AA)
        if k in (2,6,10,12):
            cv2.line(mask,(x,y-18),(x+2,y+2),255,3,cv2.LINE_AA)
            cv2.ellipse(mask,(x-3,y-15),(5,4),0,0,360,255,2,cv2.LINE_AA)
    return mask
