import unittest
import sys
import os
from unittest.mock import patch, MagicMock

# Add root dir to path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if root_dir not in sys.path:
    sys.path.append(root_dir)

# Mock modules that might not be available or heavy
sys.modules['wandb'] = MagicMock()
sys.modules['gymnasium'] = MagicMock()
sys.modules['jax'] = MagicMock()
sys.modules['jax.numpy'] = MagicMock()
sys.modules['numpy'] = MagicMock()
sys.modules['libero.libero'] = MagicMock()
sys.modules['examples.train_sim'] = MagicMock()
sys.modules['jaxrl2.agents.pixel_sac.pixel_sac_learner'] = MagicMock()
sys.modules['examples.train_utils_sim'] = MagicMock()
sys.modules['openpi.training'] = MagicMock()
sys.modules['openpi.policies'] = MagicMock()
sys.modules['openpi.shared'] = MagicMock()
sys.modules['jaxrl2.utils.general_utils'] = MagicMock()

# Now import the module to test
# We need to reload it if it was already imported to apply mocks if needed, 
# but since we are running this as a script, it should be fine.
# However, eval_sim imports at top level, so we need to be careful.
# We will just import main and patch the parts we need inside the test.

from examples import eval_sim

class TestEvalLogic(unittest.TestCase):
    
    @patch('examples.eval_sim.PixelSACLearner')
    @patch('examples.eval_sim.download')
    @patch('examples.eval_sim.policy_config')
    @patch('examples.eval_sim.openpi_config')
    @patch('examples.eval_sim.DummyEnv')
    @patch('examples.eval_sim._get_libero_env')
    @patch('examples.eval_sim.benchmark')
    @patch('examples.eval_sim.perform_control_eval')
    def test_granular_logic(self, mock_eval, mock_bench, mock_get_env, mock_dummy, mock_openpi, mock_policy, mock_download, mock_learner):
        # Setup mocks
        mock_bench.get_benchmark_dict.return_value = {"libero_90": MagicMock()}
        mock_get_env.return_value = (MagicMock(), "desc")
        
        # Path
        path = "/tmp/dsrl_pi0/logs/libero_constrained_granular_fewer_logs/dsrl_20_pi0_libero_2025_11_27_07_36_48_0000--s-7_beta_0.1_entropy_1/checkpoint260000"
        
        with patch('argparse.ArgumentParser.parse_args', return_value=MagicMock(checkpoint_path=path, tanh_distribution=True)):
            eval_sim.main()
            
        # Verify Variant
        # We can inspect the calls to PixelSACLearner to see what kwargs were passed
        args, kwargs = mock_learner.call_args
        train_kwargs = kwargs
        
        self.assertEqual(train_kwargs['beta'], 0.1)
        self.assertEqual(train_kwargs['use_entropy'], True)
        self.assertEqual(train_kwargs['tanh_distribution'], False) # Should be False for granular
        
    @patch('examples.eval_sim.PixelSACLearner')
    @patch('examples.eval_sim.download')
    @patch('examples.eval_sim.policy_config')
    @patch('examples.eval_sim.openpi_config')
    @patch('examples.eval_sim.DummyEnv')
    @patch('examples.eval_sim._get_libero_env')
    @patch('examples.eval_sim.benchmark')
    @patch('examples.eval_sim.perform_control_eval')
    def test_schedule_logic_step_0(self, mock_eval, mock_bench, mock_get_env, mock_dummy, mock_openpi, mock_policy, mock_download, mock_learner):
        mock_bench.get_benchmark_dict.return_value = {"libero_90": MagicMock()}
        mock_get_env.return_value = (MagicMock(), "desc")
        
        # Path: Step 20000, Drop 80000 -> Beta 0.3
        path = "/tmp/dsrl_pi0/logs/libero_constrained_schedule_upgrade/dsrl_82_pi0_libero_..._sched_80000/checkpoint20000"
        
        with patch('argparse.ArgumentParser.parse_args', return_value=MagicMock(checkpoint_path=path, tanh_distribution=True)):
            eval_sim.main()
            
        args, kwargs = mock_learner.call_args
        train_kwargs = kwargs
        self.assertEqual(train_kwargs['beta'], 0.3)
        self.assertEqual(train_kwargs['use_entropy'], True)

    @patch('examples.eval_sim.PixelSACLearner')
    @patch('examples.eval_sim.download')
    @patch('examples.eval_sim.policy_config')
    @patch('examples.eval_sim.openpi_config')
    @patch('examples.eval_sim.DummyEnv')
    @patch('examples.eval_sim._get_libero_env')
    @patch('examples.eval_sim.benchmark')
    @patch('examples.eval_sim.perform_control_eval')
    def test_schedule_logic_step_2(self, mock_eval, mock_bench, mock_get_env, mock_dummy, mock_openpi, mock_policy, mock_download, mock_learner):
        mock_bench.get_benchmark_dict.return_value = {"libero_90": MagicMock()}
        mock_get_env.return_value = (MagicMock(), "desc")
        
        # Path: Step 210000, Drop 80000
        # 210000 // 80000 = 2 -> Beta 0.03
        path = "/tmp/dsrl_pi0/logs/libero_constrained_schedule_upgrade/dsrl_82_pi0_libero_..._sched_80000/checkpoint210000"
        
        with patch('argparse.ArgumentParser.parse_args', return_value=MagicMock(checkpoint_path=path, tanh_distribution=True)):
            eval_sim.main()
            
        args, kwargs = mock_learner.call_args
        train_kwargs = kwargs
        self.assertAlmostEqual(train_kwargs['beta'], 0.03)

    def test_invalid_path(self):
        path = "/tmp/some_other_folder/checkpoint100"
        with patch('argparse.ArgumentParser.parse_args', return_value=MagicMock(checkpoint_path=path, tanh_distribution=True)):
            with self.assertRaises(ValueError):
                eval_sim.main()

if __name__ == '__main__':
    unittest.main()
