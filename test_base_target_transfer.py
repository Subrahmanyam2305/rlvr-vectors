import copy
import unittest
from base_target_transfer import result, baseline_boxed, advance


class BaseTargetTransferTest(unittest.TestCase):
    def test_format_only_improvement_does_not_advance(self):
        base = [{'problem_id':str(i),'gold':'1','correct':i<10,'has_boxed':i<30} for i in range(50)]
        svd = copy.deepcopy(base)
        for i in range(30,40):
            svd[i].update(correct=True,has_boxed=True)
        results = {'baseline':result(base),'random':result(copy.deepcopy(base)),
                   'math_basis':result(copy.deepcopy(base)),'svd':result(svd)}
        self.assertEqual(results['svd']['correct']-results['baseline']['correct'],10)
        self.assertEqual(baseline_boxed(results)['svd']['total'],30)
        self.assertFalse(advance(results))
        for i in (10,11): svd[i]['correct']=True
        results['svd']=result(svd)
        self.assertTrue(advance(results))
        self.assertEqual(baseline_boxed(results)['svd']['correct'],12)


if __name__ == '__main__': unittest.main()
