#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import unittest
from complex_cases import (make_variable_size_case,make_detached_mark_case,make_smooth_crossing_paths,
 make_smooth_safe_paths,make_word_gap_case,make_two_row_word_gap_case,make_connected_shapes_case)
from mark_association import associate_detached_marks
from sequence_core import segment_nodes_confidence_aware,flag_path_conflicts,extract_dp_paths
from word_gap_bridge import bridge_word_gap_fragments

class TestComplexLab(unittest.TestCase):
 def test_variable_size_shapes_stay_in_two_rows(self):
  c=make_variable_size_case();e,d=segment_nodes_confidence_aware(c['nodes'],c['glyph_h']);truth={n['shape_id']:n['row'] for n in c['nodes']}
  self.assertEqual(len(e),2);self.assertTrue(all(not x['review_required'] for x in e))
  self.assertTrue(all(len({truth[s] for s in x['shape_ids']})==1 for x in e))
  self.assertEqual({s for x in e for s in x['shape_ids']},set(truth))
 def test_overlapping_cursive_shapes_stay_in_two_rows(self):
  c=make_connected_shapes_case();e,d=segment_nodes_confidence_aware(c['nodes'],c['glyph_h']);truth={n['shape_id']:n['row'] for n in c['nodes']}
  self.assertEqual(len(e),2);self.assertTrue(all(not x['review_required'] for x in e))
  self.assertTrue(all(len({truth[s] for s in x['shape_ids']})==1 for x in e))
  self.assertEqual({s for x in e for s in x['shape_ids']},set(truth))
 def test_detached_marks_attach_to_unique_parent_and_noise_is_preserved(self):
  c=make_detached_mark_case();out=associate_detached_marks(c['components'],c['glyph_h'])
  attached={int(m):int(p) for p,ms in out['attached_marks'].items() for m in ms}
  self.assertEqual(attached,c['truth_parent']);self.assertIn(c['noise_id'],out['ambiguous_mark_ids']);self.assertEqual(out['automatic_delete_ids'],[])
 def test_mark_with_two_nearly_equal_parents_stays_ambiguous(self):
  comps=[{'shape_id':1,'bbox':[100,80,130,110],'area':400},{'shape_id':2,'bbox':[100,130,130,160],'area':400},{'shape_id':3,'bbox':[110,116,115,120],'area':12}]
  out=associate_detached_marks(comps,24)
  self.assertEqual(out['attached_marks'],{});self.assertIn(3,out['ambiguous_mark_ids']);self.assertEqual(out['automatic_delete_ids'],[])
 def test_smoothly_crossing_rows_are_flagged(self):
  c=make_smooth_crossing_paths();review,conflicts=flag_path_conflicts(c['groups'],c['glyph_h'])
  self.assertEqual(review,{0,1});self.assertTrue(any(x['kind']=='near_or_crossing_tracks' and x.get('sign_flip') for x in conflicts))
 def test_smooth_safe_rows_are_not_flagged(self):
  c=make_smooth_safe_paths();review,conflicts=flag_path_conflicts(c['groups'],c['glyph_h'])
  self.assertEqual(review,set());self.assertEqual(conflicts,[])
 def test_single_word_gap_bridges_when_curve_continues(self):
  c=make_word_gap_case();paths,_=extract_dp_paths(c['nodes'],c['glyph_h']);self.assertEqual(len(paths),2)
  merged,diag=bridge_word_gap_fragments(paths,c['glyph_h']);self.assertEqual(len(merged),1);self.assertEqual(len(merged[0]),12);self.assertEqual(len(diag['joins']),1)
 def test_two_rows_word_gaps_bridge_only_within_each_row(self):
  c=make_two_row_word_gap_case();paths,_=extract_dp_paths(c['nodes'],c['glyph_h']);merged,diag=bridge_word_gap_fragments(paths,c['glyph_h'])
  self.assertEqual(len(merged),2);self.assertEqual(len(diag['joins']),2)
  for g in merged:self.assertEqual(len({n['row'] for n in g}),1);self.assertEqual(len(g),12)

if __name__=='__main__':unittest.main(verbosity=2)
