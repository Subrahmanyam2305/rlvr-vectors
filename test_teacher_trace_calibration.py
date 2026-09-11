import unittest
from teacher_trace_calibration import trace_eligible, retained_training_count


class TeacherTraceDataTest(unittest.TestCase):
    def test_wrong_unboxed_or_unfinished_traces_are_rejected(self):
        valid={'correct':True,'has_boxed':True,'hit_token_limit':False,'finish_reason':'stop','generated_tokens':400}
        self.assertTrue(trace_eligible(valid))
        for changes in ({'correct':False},{'has_boxed':False},{'hit_token_limit':True},
                        {'finish_reason':'length'},{'generated_tokens':1024}):
            self.assertFalse(trace_eligible({**valid,**changes}))

    def test_training_groups_preserve_the_data_gate_boundary(self):
        self.assertEqual(retained_training_count(131),128)
        self.assertEqual(retained_training_count(128),128)
        self.assertEqual(retained_training_count(127),124)
        self.assertEqual(retained_training_count(0),0)


if __name__=='__main__': unittest.main()
