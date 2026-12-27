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


def make_multi_bridge_rows_mask(separations=(98,), bridge_xs=(280,650,990), bridge_width=3, glyph_h=24):
    """Two or three rows joined at several x positions into one component."""
    import cv2
    mask=np.zeros((520,1250),dtype=np.uint8);xs=[1130-i*62 for i in range(16)]
    bases=[100]
    for gap in separations:bases.append(bases[-1]+gap)
    row_ys=[]
    for ri,base in enumerate(bases):
        slope=.02+ri*.012;ys=[]
        for k,x in enumerate(xs):
            y=int(base+slope*(1130-x)+1.5*np.sin(k*.28+ri));ys.append(y)
            cv2.ellipse(mask,(x,y),(12,15),0,15,340,255,3,cv2.LINE_AA)
            if k<len(xs)-1:
                nx=xs[k+1];ny=int(base+slope*(1130-nx)+1.5*np.sin((k+1)*.28+ri))
                cv2.line(mask,(x-10,y+1),(nx+10,ny+1),255,3,cv2.LINE_AA)
        row_ys.append(ys)
    for x in bridge_xs:
        for i in range(len(bases)-1):
            y1=np.interp(x,xs[::-1],row_ys[i][::-1]);y2=np.interp(x,xs[::-1],row_ys[i+1][::-1])
            cv2.line(mask,(x,int(y1)-2),(x,int(y2)+2),255,bridge_width,cv2.LINE_AA)
    return {'mask':mask,'glyph_h':glyph_h,'rows':len(bases),'bridge_xs':list(bridge_xs)}

def make_single_line_loops_mask(amplitude=38, every=3, glyph_h=24):
    """One continuous line with strong local loops and ascender/descender excursions."""
    import cv2
    mask=np.zeros((420,1250),dtype=np.uint8);xs=[1130-i*58 for i in range(17)]
    for k,x in enumerate(xs):
        base=185+.04*(1130-x)+2*np.sin(k*.3)
        cy=base+(-amplitude if k%every==1 else (amplitude*.6 if k%every==2 else 0))
        cv2.ellipse(mask,(x,int(cy)),(19,25 if k%every else 16),0,15,340,255,3,cv2.LINE_AA)
        cv2.line(mask,(x-18,int(cy)+2),(x+18,int(cy)+2),255,3,cv2.LINE_AA)
        if k<len(xs)-1:
            nx=xs[k+1];base2=185+.04*(1130-nx)+2*np.sin((k+1)*.3)
            ny=base2+(-amplitude if (k+1)%every==1 else (amplitude*.6 if (k+1)%every==2 else 0))
            cv2.line(mask,(x-12,int(cy)+2),(nx+12,int(ny)+2),255,3,cv2.LINE_AA)
    return {'mask':mask,'glyph_h':glyph_h}
