#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import json
from pathlib import Path
from complex_cases import *
from mark_association import associate_detached_marks
from sequence_core import segment_nodes_confidence_aware,flag_path_conflicts,extract_dp_paths
from word_gap_bridge import bridge_word_gap_fragments

def main():
 out=Path(__file__).resolve().parent/'results';out.mkdir(exist_ok=True)
 result={'version':'0.3.2','synthetic_only':True,'cases':{}}
 for name,c in [('variable_size',make_variable_size_case()),('connected_shapes',make_connected_shapes_case())]:
  e,d=segment_nodes_confidence_aware(c['nodes'],c['glyph_h']);truth={int(n['shape_id']):int(n['row']) for n in c['nodes']}
  mapping={s:i for i,x in enumerate(e) if not x['review_required'] for s in x['shape_ids']}
  mixed=sum(1 for x in e if not x['review_required'] and len({truth[s] for s in x['shape_ids']})>1)
  rows={truth[s] for s in mapping};result['cases'][name]={'groups':len(e),'confident_coverage':len(mapping)/len(truth),'mixed_groups':mixed,'truth_rows':len(rows)}
 marks=make_detached_mark_case();m=associate_detached_marks(marks['components'],marks['glyph_h'])
 attached={int(a):int(p) for p,ls in m['attached_marks'].items() for a in ls}
 result['marks']={'true':len(marks['truth_parent']),'correct':sum(attached.get(s)==p for s,p in marks['truth_parent'].items()),'noise_preserved':marks['noise_id'] in m['ambiguous_mark_ids'],'deleted':len(m['automatic_delete_ids'])}
 one=make_word_gap_case();p,_=extract_dp_paths(one['nodes'],one['glyph_h']);merged,d=bridge_word_gap_fragments(p,one['glyph_h'])
 result['word_gap_single']={'fragments':len(p),'groups_after':len(merged),'joins':len(d['joins'])}
 two=make_two_row_word_gap_case();p,_=extract_dp_paths(two['nodes'],two['glyph_h']);merged,d=bridge_word_gap_fragments(p,two['glyph_h'])
 result['word_gap_two_rows']={'fragments':len(p),'groups_after':len(merged),'joins':len(d['joins']),'row_pure':all(len({n['row'] for n in g})==1 for g in merged)}
 for name,c in [('crossing',make_smooth_crossing_paths()),('safe',make_smooth_safe_paths())]:
  rev,con=flag_path_conflicts(c['groups'],c['glyph_h']);result['cases'][name]={'review_groups':sorted(rev),'conflicts':len(con)}
 (out/'metrics_0_3_2.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
