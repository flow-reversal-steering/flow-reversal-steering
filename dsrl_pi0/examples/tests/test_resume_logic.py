
import sys
import os
import unittest

# Add dsrl_pi0 to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from examples.train_utils_sim import get_beta_at_step, SCHEDULE

class TestResumeLogic(unittest.TestCase):
    def test_get_beta_at_step(self):
        # SCHEDULE = [0.005, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]
        start_beta = 0.005
        drop_every = 1000
        
        # Step < 1000: beta should be start_beta
        self.assertAlmostEqual(get_beta_at_step(start_beta, 0, drop_every), 0.005)
        self.assertAlmostEqual(get_beta_at_step(start_beta, 999, drop_every), 0.005)
        
        # Step 1000: First drop -> 0.3
        self.assertAlmostEqual(get_beta_at_step(start_beta, 1000, drop_every), 0.3)
        self.assertAlmostEqual(get_beta_at_step(start_beta, 1999, drop_every), 0.3)
        
        # Step 2000: Second drop -> 0.1
        self.assertAlmostEqual(get_beta_at_step(start_beta, 2000, drop_every), 0.1)
        
        # Step 3000: Third drop -> 0.03
        self.assertAlmostEqual(get_beta_at_step(start_beta, 3000, drop_every), 0.03)
        
        # Step 4000: Fourth drop -> 0.01
        self.assertAlmostEqual(get_beta_at_step(start_beta, 4000, drop_every), 0.01)
        
        # Step 5000: Fifth drop -> 0.003
        self.assertAlmostEqual(get_beta_at_step(start_beta, 5000, drop_every), 0.003)
        
        # Step 6000: Sixth drop -> 0.001
        self.assertAlmostEqual(get_beta_at_step(start_beta, 6000, drop_every), 0.001)
        
        # Step 7000: Beyond schedule -> 0.001
        self.assertAlmostEqual(get_beta_at_step(start_beta, 7000, drop_every), 0.001)
        
    def test_get_beta_at_step_no_drop(self):
        start_beta = 0.005
        drop_every = 0
        self.assertAlmostEqual(get_beta_at_step(start_beta, 10000, drop_every), 0.005)

if __name__ == '__main__':
    unittest.main()
