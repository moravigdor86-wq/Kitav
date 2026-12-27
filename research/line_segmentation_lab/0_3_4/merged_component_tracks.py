#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Research-only detector for two writing ridges merged into one connected component."""
from __future__ import annotations
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks, savgol_filter

def _band_peaks(binary_slice: np.ndarray, glyph_h: float):
    hist=binary_slice.sum(axis=1).astype(np.float64)
    smooth=gaussian_filter1d(hist,max(1.0,glyph_h*.075))
    if smooth.max()<2:return []
    peaks,_=find_peaks(smooth,distance=max(3,int(glyph_h*.58)),prominence=max(1.5,float(smooth.max())*.08))
    clusters=[]
    for p in sorted(int(v) for v in peaks):
        if clusters and p-clusters[-1][-1]<=glyph_h*1.35:clusters[-1].append(p)
        else:clusters.append([p])
    bands=[]
    for i,ps in enumerate(clusters):
        center=float(np.mean(ps))
        top=0 if i==0 else int((clusters[i-1][-1]+ps[0])*.5)
        bottom=len(hist) if i==len(clusters)-1 else int((ps[-1]+clusters[i+1][0])*.5)+1
        ys,xs=np.where(binary_slice[max(0,top):min(len(hist),bottom),:]>0)
        ys=ys+max(0,top)
        if len(ys)<4:continue
        bands.append({'center':center,'top':int(top),'bottom':int(bottom),
                      'anchor_y':float(np.percentile(ys,88)),'ink_pixels':int(len(ys))})
    return bands

def split_merged_component_tracks(mask: np.ndarray, glyph_h: float,
                                  min_support_ratio: float=.58):
    """Return virtual row anchors only when at least two horizontal ridges persist.

    A single connected ink component is not assumed to be one row. The component
    is sliced along x, vertical density bands are detected, and candidate ridges
    are tracked across slices. Low-support or ambiguous splits are surfaced for
    review instead of being silently accepted.
    """
    binary=(np.asarray(mask)>0).astype(np.uint8)
    h,w=binary.shape
    n,labels,stats,cents=cv2.connectedComponentsWithStats(binary,8)
    gh=max(4.0,float(glyph_h));all_anchors=[];diagnostics=[];ambiguous_components=[]
    for sid in range(1,n):
        x,y,cw,ch,area=[int(v) for v in stats[sid]]
        if area<gh*gh*.7 or cw<gh*4 or ch<gh*1.65:continue
        step=max(8,int(round(gh*.9)));slices=[]
        for sl,x0 in enumerate(range(x,x+cw,step)):
            x1=min(x+cw,x0+step)
            roi=(labels[y:y+ch,x0:x1]==sid).astype(np.uint8)
            slices.append({'index':sl,'x0':x0,'x1':x1,'bands':_band_peaks(roi,gh)})
        tracks=[]
        for sl in slices:
            candidates=[]
            for ti,t in enumerate(tracks):
                last=t['obs'][-1];gap=sl['index']-last['slice']
                if gap>2:continue
                pred=last['center']+last.get('velocity',0.0)*gap
                for bi,b in enumerate(sl['bands']):
                    delta=abs(b['center']-pred)
                    if delta<=gh*.95:candidates.append((delta,ti,bi))
            used_t=set();used_b=set()
            for delta,ti,bi in sorted(candidates):
                if ti in used_t or bi in used_b:continue
                obs=tracks[ti]['obs'];prev=obs[-1];gap=sl['index']-prev['slice']
                vel=(sl['bands'][bi]['center']-prev['center'])/max(1,gap);b=sl['bands'][bi]
                obs.append({'slice':sl['index'],'center':b['center'],'anchor_y':b['anchor_y'],
                  'top':b['top'],'bottom':b['bottom'],'ink_pixels':b['ink_pixels'],
                  'x0':sl['x0'],'x1':sl['x1'],'velocity':vel})
                used_t.add(ti);used_b.add(bi)
            for bi,b in enumerate(sl['bands']):
                if bi not in used_b:
                    tracks.append({'obs':[{'slice':sl['index'],'center':b['center'],'anchor_y':b['anchor_y'],
                      'top':b['top'],'bottom':b['bottom'],'ink_pixels':b['ink_pixels'],
                      'x0':sl['x0'],'x1':sl['x1'],'velocity':0.0}]})
        need=max(5,int(len(slices)*min_support_ratio))
        stable=[t for t in tracks if len(t['obs'])>=need]
        stable.sort(key=lambda t:len(t['obs']),reverse=True);stable=stable[:4]
        if len(stable)<2:
            multi_band_slices=sum(1 for sl in slices if len(sl['bands'])>=2)
            if multi_band_slices>=max(4,int(len(slices)*.30)):
                ambiguous_components.append({'component_id':sid,'bbox':[x,y,x+cw,y+ch],
                    'reason':'multiple_bands_seen_but_two_persistent_tracks_not_confirmed',
                    'multi_band_slices':multi_band_slices,'slice_count':len(slices),'review_required':True})
            continue
        common=set(o['slice'] for o in stable[0]['obs'])
        for t in stable[1:]:common &= set(o['slice'] for o in t['obs'])
        if len(common)<need:
            ambiguous_components.append({'component_id':sid,'bbox':[x,y,x+cw,y+ch],
                'reason':'tracks_do_not_overlap_for_enough_slices','common_slices':len(common),
                'required_slices':need,'slice_count':len(slices),'review_required':True})
            continue
        separations=[]
        for ix in sorted(common):
            vals=sorted(o['center'] for t in stable for o in t['obs'] if o['slice']==ix)
            separations.extend(np.diff(vals).tolist())
        if not separations or float(np.median(separations))<gh*1.55:
            ambiguous_components.append({'component_id':sid,'bbox':[x,y,x+cw,y+ch],
                'reason':'vertical_track_separation_too_small',
                'median_separation_px':float(np.median(separations)) if separations else None,
                'slice_count':len(slices),'review_required':True})
            continue
        stable=sorted(stable,key=lambda t:float(np.median([o['center'] for o in t['obs']])))
        created=[]
        for rid,t in enumerate(stable):
            # A bridge stroke may contaminate one vertical slice. A 3-sample
            # median rejects that isolated anchor outlier, not the row slope.
            ordered_obs=sorted(t['obs'],key=lambda o:o['slice'])
            raw_y=np.asarray([float(o['anchor_y']) for o in ordered_obs],dtype=np.float64)
            stable_y=median_filter(raw_y,size=3,mode='nearest')
            if stable_y.size>=5:
                stable_y=savgol_filter(stable_y,window_length=5,polyorder=2,mode='interp')
            corrections=[]
            for o,anchor_y in zip(ordered_obs,stable_y):
                vx=(o['x0']+o['x1'])*.5
                virtual_id=int(sid*100000+rid*1000+o['slice']);yy=y+float(anchor_y)
                corrections.append(abs(float(anchor_y)-float(o['anchor_y'])))
                created.append({'x':float(vx),'y':float(yy),'shape_id':virtual_id,
                  'bbox':[int(o['x0']),int(y+o['top']),int(o['x1']),int(y+o['bottom'])],
                  'area':int(o['ink_pixels']),'source_component_id':int(sid),'track_id':int(rid),
                  'raw_anchor_y':float(y+o['anchor_y']),
                  'anchor_smoothing_delta':float(abs(float(anchor_y)-float(o['anchor_y'])))})
            t['anchor_smoothing']={'method':'median_3+savgol_5',
              'max_delta_px':float(max(corrections,default=0.0)),
              'median_delta_px':float(np.median(corrections)) if corrections else 0.0}
        all_anchors.extend(created)
        support=[len(t['obs']) for t in stable]
        support_ratio=min(support)/max(1,len(slices))
        low_support=support_ratio<.82
        diagnostics.append({'component_id':sid,'bbox':[x,y,x+cw,y+ch],
          'slice_count':len(slices),'tracks':len(stable),'support':support,
          'minimum_support_ratio':round(float(support_ratio),4),
          'review_required':bool(low_support),
          'review_reason':'insufficient_track_support_across_component' if low_support else None,
          'median_track_separation_px':round(float(np.median(separations)),2),
          'virtual_anchors':len(created),
          'anchor_smoothing':[t.get('anchor_smoothing',{}) for t in stable]})
    return all_anchors,{'split_components':len(diagnostics),'tracks':diagnostics,
      'ambiguous_components':ambiguous_components,
      'review_required_components':sum(1 for d in diagnostics if d['review_required'])+len(ambiguous_components),
      'policy':'Split only when two persistent ink ridges are supported across most of the component; partial/ambiguous tracks require review.'}
