#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import unittest,cv2
from physical_bridge_cases import make_multi_bridge_rows_mask,make_single_line_loops_mask
from merged_component_tracks import split_merged_component_tracks
from sequence_core import flag_path_conflicts

class TestMultiBridgeRows(unittest.TestCase):
    def _groups(self,mask,glyph_h):
        anchors,diag=split_merged_component_tracks(mask,glyph_h)
        tids=sorted({a['track_id'] for a in anchors})
        groups=[]
        for tid in tids:
            groups.append(sorted([{'x':a['x'],'y':a['y'],'shape_id':a['shape_id']} for a in anchors if a['track_id']==tid],
                                 key=lambda n:n['x'],reverse=True))
        return anchors,diag,groups
    def test_two_rows_with_multiple_bridge_strokes_remain_two_tracks(self):
        c=make_multi_bridge_rows_mask((100,),(280,650,990),3)
        self.assertEqual(cv2.connectedComponentsWithStats((c['mask']>0).astype('uint8'),8)[0]-1,1)
        a,d,g=self._groups(c['mask'],c['glyph_h'])
        self.assertEqual(len(g),2);self.assertEqual([len(x) for x in g],[44,44])
        review,conflicts=flag_path_conflicts(g,c['glyph_h'])
        self.assertEqual(review,set());self.assertEqual(conflicts,[])
    def test_three_rows_with_multiple_bridges_remain_three_tracks(self):
        c=make_multi_bridge_rows_mask((95,95),(300,600,900),4)
        self.assertEqual(cv2.connectedComponentsWithStats((c['mask']>0).astype('uint8'),8)[0]-1,1)
        a,d,g=self._groups(c['mask'],c['glyph_h'])
        self.assertEqual(len(g),3);self.assertEqual([len(x) for x in g],[44,44,44])
        review,conflicts=flag_path_conflicts(g,c['glyph_h'])
        self.assertEqual(review,set());self.assertEqual(conflicts,[])
    def test_single_line_with_strong_loops_is_not_split(self):
        for amplitude in (38,55):
            a,d=split_merged_component_tracks(make_single_line_loops_mask(amplitude)['mask'],24)
            self.assertEqual(d['split_components'],0);self.assertEqual(a,[])
if __name__=='__main__': unittest.main(verbosity=2)
