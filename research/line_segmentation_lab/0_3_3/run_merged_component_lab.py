#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from physical_bridge_cases import make_physically_touched_rows_mask,make_single_line_ascenders_mask
from merged_component_tracks import split_merged_component_tracks
from sequence_core import flag_path_conflicts

def main():
    out=Path(__file__).resolve().parent/'results';out.mkdir(exist_ok=True)
    case=make_physically_touched_rows_mask(True);anchors,diag=split_merged_component_tracks(case['mask'],case['glyph_h'])
    groups=[]
    for tid in sorted({a['track_id'] for a in anchors}):
        groups.append(sorted([{'x':a['x'],'y':a['y'],'shape_id':a['shape_id']} for a in anchors if a['track_id']==tid],key=lambda n:n['x'],reverse=True))
    review,conflicts=flag_path_conflicts(groups,case['glyph_h'])
    cc=cv2.connectedComponentsWithStats((case['mask']>0).astype('uint8'),8)[0]-1
    old=make_single_line_ascenders_mask();old_anchors,old_diag=split_merged_component_tracks(old,24)
    summary={'version':'0.3.3','synthetic_only':True,'connected_components':cc,
      'detected_tracks':len(groups),'anchors_per_track':[len(g) for g in groups],
      'median_track_separation_px':diag['tracks'][0]['median_track_separation_px'] if diag['tracks'] else None,
      'support':diag['tracks'][0]['support'] if diag['tracks'] else [],
      'minimum_support_ratio':diag['tracks'][0]['minimum_support_ratio'] if diag['tracks'] else None,
      'review_required':bool(review or conflicts or diag['review_required_components']),
      'single_line_ascender_splits':old_diag['split_components']}
    rgb=np.stack([case['mask']]*3,axis=-1);im=Image.fromarray(rgb);draw=ImageDraw.Draw(im)
    palette=[(30,130,220),(225,120,30)]
    for a in anchors:
        x,y=round(a['x']),round(a['y']);c=palette[int(a['track_id'])%2]
        draw.ellipse((x-4,y-4,x+4,y+4),fill=c,outline=(0,0,0))
    im.save(out/'physically_touched_two_rows_overlay.png')
    (out/'metrics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
