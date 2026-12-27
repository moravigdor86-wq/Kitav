#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import unittest
import cv2
import numpy as np
from physical_bridge_cases import make_physically_touched_rows_mask,make_single_line_ascenders_mask
from merged_component_tracks import split_merged_component_tracks
from sequence_core import flag_path_conflicts

class TestMergedComponents(unittest.TestCase):
    def test_two_rows_joined_by_one_ink_bridge_recover_two_tracks(self):
        case=make_physically_touched_rows_mask(True);mask=case['mask']
        cc=cv2.connectedComponentsWithStats((mask>0).astype('uint8'),8)[0]-1
        self.assertEqual(cc,1)
        anchors,diag=split_merged_component_tracks(mask,case['glyph_h'])
        self.assertEqual(diag['split_components'],1)
        tids=sorted({a['track_id'] for a in anchors});self.assertEqual(len(tids),2)
        groups=[]
        for tid in tids:
            g=sorted([{'x':a['x'],'y':a['y'],'shape_id':a['shape_id']} for a in anchors if a['track_id']==tid],key=lambda n:n['x'],reverse=True)
            self.assertEqual(len(g),41);groups.append(g)
        self.assertGreater(diag['tracks'][0]['median_track_separation_px'],case['glyph_h']*2)
        review,conflicts=flag_path_conflicts(groups,case['glyph_h'])
        self.assertEqual(review,set());self.assertEqual(conflicts,[])
        self.assertFalse(diag['tracks'][0]['review_required'])

    def test_single_line_ascenders_and_descenders_are_not_split(self):
        anchors,diag=split_merged_component_tracks(make_single_line_ascenders_mask(),24)
        self.assertEqual(diag['split_components'],0);self.assertEqual(anchors,[])

    def test_75_bridge_variants_are_safe_or_explicitly_reviewed(self):
        accepted=reviewed=silent=0
        for separation in (78,90,98,112,130):
            for bridge_x in (280,480,650,820,990):
                for bridge_width in (2,4,6):
                    mask=np.zeros((430,1200),dtype=np.uint8);xs=[1080-i*62 for i in range(15)];row_ys=[]
                    for row,base in enumerate((140,140+separation)):
                        slope=.045 if row==0 else .03;ys=[]
                        for k,x in enumerate(xs):
                            yy=int(base+slope*(1080-x)+2*np.sin(k*.33+row));ys.append(yy)
                            cv2.ellipse(mask,(x,yy),(12,15),0,15,340,255,3,cv2.LINE_AA)
                            if k<14:
                                nx=xs[k+1];ny=int(base+slope*(1080-nx)+2*np.sin((k+1)*.33+row))
                                cv2.line(mask,(x-10,yy+1),(nx+10,ny+1),255,3,cv2.LINE_AA)
                        row_ys.append(ys)
                    y1=np.interp(bridge_x,xs[::-1],row_ys[0][::-1]);y2=np.interp(bridge_x,xs[::-1],row_ys[1][::-1])
                    cv2.line(mask,(bridge_x,int(y1)-2),(bridge_x,int(y2)+2),255,bridge_width,cv2.LINE_AA)
                    self.assertEqual(cv2.connectedComponentsWithStats((mask>0).astype('uint8'),8)[0]-1,1)
                    anchors,diag=split_merged_component_tracks(mask,24)
                    tids=sorted({a['track_id'] for a in anchors})
                    groups=[]
                    for tid in tids:
                        groups.append(sorted([{'x':a['x'],'y':a['y'],'shape_id':a['shape_id']} for a in anchors if a['track_id']==tid],key=lambda n:n['x'],reverse=True))
                    conflicts_review,conflicts=flag_path_conflicts(groups,24) if len(groups)>1 else ({0},[{'kind':'not_two_tracks'}])
                    td=diag['tracks'][0] if diag['tracks'] else None
                    needs_review=(td is None or td['review_required'] or bool(conflicts_review or conflicts) or len(tids)!=2 or bool(diag['ambiguous_components']))
                    if needs_review:reviewed+=1
                    elif diag['split_components']==1:accepted+=1
                    else:silent+=1
        self.assertEqual((accepted,reviewed,silent),(59,16,0))

if __name__=='__main__':unittest.main(verbosity=2)
