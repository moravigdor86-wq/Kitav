#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Synthetic ground-truth cases for complex Hebrew-line segmentation tests."""
from __future__ import annotations
import math
import numpy as np

def make_variable_size_case(seed=20261225):
    rng=np.random.default_rng(seed); nodes=[];sid=0; xs=[1120-i*78 for i in range(13)]
    for row,base in enumerate((150.,268.)):
        for k,x in enumerate(xs):
            scale=float(rng.uniform(.62,1.42));w=14+11*scale;h=15+10*scale
            y=base-.045*(x-600)+1.3*math.sin(k*.6)+rng.normal(0,1)
            nodes.append({'shape_id':sid,'row':row,'x':float(x),'y':float(y),'bbox':[x-w/2,y-h/2,x+w/2,y+h/2],'width':w,'height':h,'area':int(.62*w*h),'orientation':float(rng.normal(0,.12))});sid+=1
    return {'name':'variable_size','nodes':nodes,'glyph_h':24,'truth_rows':2}

def make_detached_mark_case(seed=20261225):
    rng=np.random.default_rng(seed+17); comps=[];parents={};sid=0;xs=[1080-i*82 for i in range(10)]
    for row,base in enumerate((150.,278.)):
        for k,x in enumerate(xs):
            scale=float(rng.uniform(.85,1.15));w,h=22*scale,26*scale;y=base+1.1*math.sin(k*.7)
            comps.append({'shape_id':sid,'bbox':[x-w/2,y-h/2,x+w/2,y+h/2],'area':int(w*h*.48),'row':row,'kind':'base'});parent=sid;sid+=1
            if k in (1,4,7,8):
                mw,mh=5.,4.;mx=x+float(rng.normal(0,1.5));my=y-h*.62
                comps.append({'shape_id':sid,'bbox':[mx-mw/2,my-mh/2,mx+mw/2,my+mh/2],'area':12,'row':row,'kind':'mark'});parents[sid]=parent;sid+=1
    comps.append({'shape_id':sid,'bbox':[580,208,585,212],'area':10,'row':None,'kind':'noise'})
    return {'components':comps,'truth_parent':parents,'noise_id':sid,'glyph_h':24,'expected_marks':len(parents)}

def make_smooth_crossing_paths(glyph_h=24.):
    xs=np.linspace(80,1120,20);a=[];b=[]
    for i,x in enumerate(xs):
        t=(x-600)/520;y1=205+82*t+28*t*t;y2=205-82*t-28*t*t
        for g,y,base in ((a,y1,0),(b,y2,100)):
            w=h=20.;g.append({'shape_id':base+i,'x':float(x),'y':float(y),'bbox':[x-w/2,y-h/2,x+w/2,y+h/2],'width':w,'height':h,'area':120})
    return {'groups':[a,b],'glyph_h':glyph_h,'minimum_center_gap':0.}

def make_smooth_safe_paths(glyph_h=24.):
    xs=np.linspace(80,1120,20);a=[];b=[]
    for i,x in enumerate(xs):
        t=(x-600)/520;center=205+45*t+18*t*t;sep=58+10*math.sin(t*math.pi)
        for g,y,base in ((a,center-sep/2,0),(b,center+sep/2,100)):
            w=h=20.;g.append({'shape_id':base+i,'x':float(x),'y':float(y),'bbox':[x-w/2,y-h/2,x+w/2,y+h/2],'width':w,'height':h,'area':120})
    return {'groups':[a,b],'glyph_h':glyph_h,'minimum_center_gap':min(abs(a[i]['y']-b[i]['y']) for i in range(len(a)))}

def make_word_gap_case():
    nodes=[];sid=0;xs=[1110-i*50 for i in range(6)]+[670-i*50 for i in range(6)]
    for k,x in enumerate(xs):
        y=180+.045*(900-x)+1.2*math.sin(k*.4);w=18+(k%3)*2;h=22+(k%2)*3
        nodes.append({'shape_id':sid,'row':0,'x':float(x),'y':float(y),'bbox':[x-w/2,y-h/2,x+w/2,y+h/2],'width':w,'height':h,'area':int(w*h*.55),'orientation':.02});sid+=1
    return {'name':'word_gap','nodes':nodes,'glyph_h':24,'truth_rows':1}

def make_connected_shapes_case(seed=20261225):
    rng=np.random.default_rng(seed+53);nodes=[];sid=0;xs=[1110-i*39 for i in range(16)]
    for row,base in enumerate((145.,258.)):
        for k,x in enumerate(xs):
            w=float(rng.uniform(36,46));h=float(rng.uniform(19,30));y=base+.04*(1000-x)+2*math.sin(k*.33)+rng.normal(0,.8)
            nodes.append({'shape_id':sid,'row':row,'x':float(x),'y':float(y),'bbox':[x-w/2,y-h/2,x+w/2,y+h/2],'width':w,'height':h,'area':int(w*h*.44),'orientation':float(rng.normal(0,.08))});sid+=1
    return {'name':'connected_shapes','nodes':nodes,'glyph_h':24,'truth_rows':2}

def make_two_row_word_gap_case(glyph_h=24):
    nodes=[];sid=0
    for row,base in enumerate((145.,270.)):
        xs=[1110-i*50 for i in range(6)]+[670-i*50 for i in range(6)]
        for x in xs:
            y=base+.035*(900-x)+.8*math.sin(sid*.31);w=18+(sid%3)*2;h=22+(sid%2)*2
            nodes.append({'shape_id':sid,'row':row,'x':float(x),'y':float(y),'bbox':[x-w/2,y-h/2,x+w/2,y+h/2],'width':w,'height':h,'area':int(w*h*.5),'orientation':0.});sid+=1
    return {'name':'two_row_word_gaps','nodes':nodes,'glyph_h':glyph_h,'truth_rows':2}
