import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from phase2_rag.corpus import windows, heading, page_text
class CorpusChecks(unittest.TestCase):
 def test_window_coverage(self):
  text=' '.join(str(i) for i in range(501))
  parts=list(windows(text))
  self.assertEqual(set(text.split()),set(' '.join(parts).split()))
  self.assertEqual(parts[0].split()[-40:],parts[1].split()[:40])
 def test_bad_window(self):
  with self.assertRaises(ValueError): list(windows('text',20,20))
 def test_headings(self):
  self.assertTrue(heading('3.2 Results'))
  self.assertTrue(heading('ABSTRACT'))
  self.assertFalse(heading('Our results demonstrate a large improvement.'))
 def test_column_order(self):
  class Page:
   class rect: width=600
   def get_text(self,kind):
    return [(20,10,580,30,'Heading',0,0),(20,40,280,60,'Left1',1,0),(320,40,580,60,'Right1',2,0),(20,70,280,90,'Left2',3,0),(320,70,580,90,'Right2',4,0)]
  self.assertEqual(page_text(Page()).splitlines(),['Heading','Left1','Left2','Right1','Right2'])
if __name__=='__main__': unittest.main()
