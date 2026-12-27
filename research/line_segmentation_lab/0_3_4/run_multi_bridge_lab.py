#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import cv2
from physical_bridge_cases import make_multi_bridge_rows_mask,make_single_line_loops_mask
from merged_component_tracks import split_merged_component_tracks
from sequence_core import flag_path_conflicts

def main():
    result={'version':'0.3.4','synthetic_only':True,'cases':{}}
    for name,c in [('two_rows_multiple_bridges',make_multi_bridge_rows_mask((100,),(280,650,990),3)),
                   ('three_rows_multiple_bridges',make_multi_bridge_rows_mask((95,95),(300,600,900),4))]:
        a,d=split_merged_component_tracks(c['mask'],c['glyph_h'])
        tids=sorted({x['track_id'] for x in a});groups=[]
        for tid in tids:
            groups.append(sorted([{'x':x['x'],'y':x['y'],'shape_id':x['shape_id']} for x in a if x['track_id']==tid],
                                 key=lambda n:n['x'],reverse=True))
        review,conflicts=flag_path_conflicts(groups,c['glyph_h']) if len(groups)>1 else ({0},[{'kind':'not_enough_tracks'}])
        result['cases'][name]={'connected_components':cv2.connectedComponentsWithStats((c['mask']>0).astype('uint8'),8)[0]-1,
          'expected_tracks':c['rows'],'detected_tracks':len(tids),'anchors_per_track':[len(g) for g in groups],
          'review_groups':sorted(review),'conflicts':conflicts}
    a,d=split_merged_component_tracks(make_single_line_loops_mask(55)['mask'],24)
    result['single_line_strong_loops']={'splits':d['split_components'],'anchors':len(a)}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    p=Path(__file__).resolve().parent/'metrics_0_3_4.json'
    p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
